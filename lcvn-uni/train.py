import os
import re
import logging
import argparse
import yaml
import torch
import torch.distributed as dist

from transformers import EarlyStoppingCallback, StopStringCriteria, set_seed
from transformers.generation import StoppingCriteriaList
from transformers.utils import logging as hf_logging

from scripts.run_config import create_run_name
from scripts.training_arguments import WrappedSeq2SeqTrainingArguments
from scripts.load_data import load_data, tokenize_dataset
from scripts.load_model import load_model
from scripts.evaluator import VisualizationEvaluator

hf_logging.set_verbosity_error()
logger = logging.getLogger(__name__)

WANDB_API_KEY = "<YOUR_WANDB_KEY_API>"
WANDB_ENTITY = "<YOUR_WANDB_ENTITY>"
PROJECT_NAME = "<YOUR_PROJECT_NAME>"


def find_latest_valid_checkpoint(ckpt_dir):
    """Find the latest valid checkpoint (contains trainer_state.json) in the directory."""
    if not os.path.exists(ckpt_dir):
        return None

    checkpoint_dirs = [
        d for d in os.listdir(ckpt_dir)
        if os.path.isdir(os.path.join(ckpt_dir, d)) and re.match(r"checkpoint-\d+", d)
    ]

    checkpoint_dirs = sorted(checkpoint_dirs, key=lambda x: int(x.split("-")[-1]), reverse=True)

    for ckpt in checkpoint_dirs:
        trainer_state_path = os.path.join(ckpt_dir, ckpt, "trainer_state.json")
        if os.path.isfile(trainer_state_path):
            print(f"[INFO] Found valid checkpoint: {ckpt}")
            return os.path.join(ckpt_dir, ckpt)

    print("[INFO] No valid checkpoint found.")
    return None


def init(args):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    env_local_rank = os.environ.get("LOCAL_RANK")
    if env_local_rank is not None:
        args.local_rank = int(env_local_rank)
    if args.local_rank is not None and torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)

    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)

    setting_type = "interleaved"
    with open(os.path.join(args.cfg_path, setting_type + '.yaml')) as f:
        training_cfg = yaml.safe_load(f.read())

    if args.train_bz:
        training_cfg['hyper']['train_batch_size'] = args.train_bz
    if args.val_bz:
        training_cfg['hyper']['val_batch_size'] = args.val_bz
    if args.grad_acc:
        training_cfg['hyper']['grad_accumulation'] = args.grad_acc

    sup_hyper = training_cfg["hyper"]

    args.run_name = args.note + create_run_name(args, training_cfg)

    eval_strategy = args.eval_strategy if args.eval_strategy is not None else ("steps" if args.do_single_step_eval else "no")
    save_steps = args.save_steps if args.save_steps is not None else (training_cfg['save']['save_steps'] if training_cfg['save']['save_strategy'] == "steps" else 2000)
    logging_steps = args.logging_steps if args.logging_steps is not None else training_cfg['logging']['logging_step']
    output_dir = os.path.join(args.output, args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    training_args = WrappedSeq2SeqTrainingArguments(
        output_dir=output_dir,
        remove_unused_columns=False,
        evaluation_strategy=eval_strategy,
        eval_steps=training_cfg['eval']['eval_steps'] if eval_strategy == "steps" else None,
        save_strategy=training_cfg['save']['save_strategy'],
        save_steps=save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        learning_rate=sup_hyper['lr'] if sup_hyper else 0,
        per_device_train_batch_size=sup_hyper['train_batch_size'] if sup_hyper else 0,
        gradient_accumulation_steps=sup_hyper['grad_accumulation'] if sup_hyper else 0,
        per_device_eval_batch_size=sup_hyper['val_batch_size'] if sup_hyper else training_cfg['hyper']['val_batch_size'],
        num_train_epochs=sup_hyper['epochs'] if sup_hyper else 0,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        bf16=args.bfloat16,
        bf16_full_eval=args.bfloat16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=bool(args.vq_cache_dir),
        dataloader_persistent_workers=bool(args.vq_cache_dir and args.dataloader_num_workers > 0),
        logging_steps=logging_steps,
        logging_strategy="steps",
        disable_tqdm=False,
        push_to_hub=False,
        predict_with_generate=training_cfg['model']['predict_with_generate'],
        generation_max_new_tokens=training_cfg['model']['generation_max_new_tokens'],
        generation_num_beams=training_cfg['model']['generation_num_beams'],
    )

    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = int(os.environ.get("RANK", args.local_rank if args.local_rank is not None else 0))

    if args.report_to == "wandb" and rank == 0:
        import wandb
        init_args = {}
        api_key = os.getenv("WANDB_API_KEY", WANDB_API_KEY)
        if api_key and api_key != "<YOUR_WANDB_KEY_API>":
            wandb.login(key=api_key)
        if "MLFLOW_EXPERIMENT_ID" in os.environ:
            init_args["group"] = os.environ["MLFLOW_EXPERIMENT_ID"]
        wandb.init(
            project=os.getenv("WANDB_PROJECT", PROJECT_NAME),
            name=args.run_name,
            entity=os.getenv("WANDB_ENTITY", WANDB_ENTITY),
            **init_args,
        )
        wandb.config.update(training_args, allow_val_change=True)
        training_args.report_to = ["wandb"]
    else:
        training_args.report_to = []

    if args.model_ckpt is not None:
        trainer_state_file = os.path.join(args.model_ckpt, "trainer_state.json")
        if os.path.isfile(trainer_state_file):
            training_args.load_weights_from = args.model_ckpt
        else:
            latest_ckpt = find_latest_valid_checkpoint(args.model_ckpt)
            if latest_ckpt:
                print(f"[INFO] Found latest valid checkpoint: {latest_ckpt}")
                training_args.load_weights_from = latest_ckpt
            else:
                print(f"[INFO] No valid checkpoint found in directory: {args.model_ckpt}")
                training_args.load_weights_from = None
    else:
        training_args.load_weights_from = None

    return training_cfg, training_args


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="anole")
    parser.add_argument("--base_model_path", type=str, default="leloy/Anole-7b-v0.1-hf")
    parser.add_argument("--data", type=str, nargs="+")
    parser.add_argument("--data_dir", type=str, default="data_samples")
    parser.add_argument("--val_split", type=str, default="val_seen")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--decoder_type", type=str, default='anole')
    parser.add_argument('--note', type=str, default="debug")
    parser.add_argument('--image_seq_length', type=int, default=784)
    parser.add_argument('--no_perceptual_loss', action="store_true")

    # model argument
    parser.add_argument('--model_ckpt', type=str, default=None, help='path of the checkpoint')
    parser.add_argument('--load_last_checkpoint', action='store_true')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)

    # training arguments
    parser.add_argument('--do_train', action='store_true')
    parser.add_argument('--do_single_step_eval', action='store_true')
    parser.add_argument('--do_task_level_eval', action='store_true')
    parser.add_argument('--do_rollout_eval', action='store_true')
    parser.add_argument('--cfg_path', type=str, default='cfg')
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--max_steps', type=int, default=-1)
    parser.add_argument('--warmup_ratio', type=float, default=0.0)
    parser.add_argument('--warmup_steps', type=int, default=0)
    parser.add_argument('--save_steps', type=int, default=None)
    parser.add_argument('--save_total_limit', type=int, default=5)
    parser.add_argument('--logging_steps', type=int, default=None)
    parser.add_argument('--eval_strategy', type=str, default=None)
    parser.add_argument('--max_source_length', type=int, default=3100)
    parser.add_argument('--augment_max_k', type=int, default=8)
    parser.add_argument('--dataloader_num_workers', type=int, default=0)
    parser.add_argument('--vq_cache_dir', type=str, default=None)
    parser.add_argument('--dynamic_padding', action='store_true')
    parser.add_argument('--fast_loss', action='store_true')
    parser.add_argument('--gradient_checkpointing', action='store_true')

    # input format argument
    parser.add_argument('--input_format', type=str, default="anole")

    # output configuration
    parser.add_argument('--output', type=str, default='outputs')
    parser.add_argument('--report_to', type=str, default="wandb")
    parser.add_argument('--cache_dir', type=str, default=None)

    # randomness
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument("--local_rank", type=int, default=None)

    # debug
    parser.add_argument('--toy', action='store_true')

    # shortcut customization
    parser.add_argument('--train_bz', type=int, default=None)
    parser.add_argument('--val_bz', type=int, default=None)
    parser.add_argument('--grad_acc', type=int, default=None)

    # Precision argument: only support bfloat16, remove fp16
    parser.add_argument('--bfloat16', action='store_true', help='Whether to use bfloat16 precision')

    args = parser.parse_args()

    if args.model in ['anole']:
        args.decoder_type = args.model
        assert args.input_format == "anole"

    if args.decoder_type in ['anole']:
        args.note = args.note + f"image_seq_len-{str(args.image_seq_length)}-"

    training_cfg, training_args = init(args)

    print(f'Preparing the {args.data} dataset (val_split={args.val_split})... ')
    data = load_data(
        dataset=args.data,
        data_dir=args.data_dir,
        val_split=args.val_split,
        max_eval_samples=args.max_eval_samples,
    )

    if len(data) == 2:
        train_split, eval_split, test_split = data['train'], None, data['test']
    else:
        try:
            train_split, eval_split, test_split = data['train'], data['dev'], data['test']
        except KeyError:
            train_split, eval_split, test_split = data['train'], data['validation'], data['test']

    if args.toy:
        print('Only using toy examples for debugging...')
        train_split = train_split.select(list(range(min(100, len(train_split)))))
        if eval_split is not None:
            eval_split = eval_split.select(list(range(min(10, len(eval_split)))))
        test_split = test_split.select(list(range(min(10, len(test_split)))))

    model_processor = load_model(args, training_cfg)
    model, processor = model_processor['model'], model_processor["processor"]

    world_eval_bs = training_args.per_device_eval_batch_size * max(1, torch.cuda.device_count())
    if eval_split is not None and (args.do_single_step_eval or training_args.evaluation_strategy != "no"):
        if len(eval_split) >= world_eval_bs:
            eval_data_num = (len(eval_split) // world_eval_bs) * world_eval_bs
            eval_split = eval_split.select(list(range(eval_data_num)))
        eval_split = eval_split.filter(
            lambda ex: ex['train_task'] in ('action_reasoning', 'instruction_navigation') or len(ex['label_imgs']) > 0
        )
        print(f"Eval Num: {len(eval_split)}")
    elif eval_split is not None:
        print(f"Eval split filter skipped (evaluation_strategy={training_args.evaluation_strategy}, len={len(eval_split)}).")

    if test_split is not None and not args.do_task_level_eval:
        if len(test_split) >= world_eval_bs:
            test_data_num = (len(test_split) // world_eval_bs) * world_eval_bs
            test_split = test_split.select(list(range(test_data_num)))

    tokenized_data, max_source_length, max_target_length = tokenize_dataset(
        train_split=train_split,
        eval_split=eval_split,
        test_split=test_split,
        model=model,
        processor=processor,
        input_format=args.input_format,
        interleave=True,
        data_name="-".join(args.data),
        max_source_length=args.max_source_length,
        augment_max_k=args.augment_max_k,
        vq_cache_dir=args.vq_cache_dir,
        dynamic_padding=args.dynamic_padding,
    )

    training_args.generation_max_new_tokens = max_target_length + 100
    print(f"generation_max_new_tokens: {training_args.generation_max_new_tokens}")

    from functools import partial
    from scripts.data_collator import customize_data_collator
    from scripts.customize_trainer import CustomizeSeq2SeqTrainer

    data_collator_fn = (
        partial(customize_data_collator, pad_token_id=int(processor.tokenizer.pad_token_id))
        if args.dynamic_padding
        else customize_data_collator
    )

    training_args.label_smoothing_factor = 0.1

    kwargs = dict()
    if args.model in ['anole']:
        kwargs['multimodal_generation_mode'] = "interleaved-text-image"
        kwargs['stopping_criteria'] = StoppingCriteriaList(
            [StopStringCriteria(stop_strings=["<reserved08706>", "</s>"], tokenizer=processor.tokenizer)]
        )
        training_args.customize_gen_stopping_criteria = StoppingCriteriaList(
            [StopStringCriteria(stop_strings=["<reserved08706>", "</s>"], tokenizer=processor.tokenizer)]
        )

    import wandb as _wandb
    wandb_dir = _wandb.run.dir if "wandb" in training_args.report_to and training_args.local_rank <= 0 and _wandb.run else None

    trainer = CustomizeSeq2SeqTrainer(
        args=training_args,
        model=model,
        evaluator=VisualizationEvaluator(
            args=args,
            bin_step=training_cfg['action_token_generation']['bin_step'],
        ),
        tokenizer=processor,
        data_collator=data_collator_fn,
        train_dataset=tokenized_data['train'],
        eval_dataset=tokenized_data['eval'] if 'eval' in tokenized_data else tokenized_data['test'],
        eval_examples=eval_split if 'eval' in tokenized_data else test_split,
        wandb_run_dir=wandb_dir,
        image_loss_func=not args.no_perceptual_loss,
        action_cfg=training_cfg.get('action_token_generation'),
        fast_loss=args.fast_loss,
        val_split=args.val_split,
    )

    if training_args.local_rank <= 0:
        print(f"Resolved training config: output_dir={training_args.output_dir}, lr={training_args.learning_rate}, per_device_bs={training_args.per_device_train_batch_size}, grad_acc={training_args.gradient_accumulation_steps}, warmup_steps={training_args.warmup_steps}, save_steps={training_args.save_steps}, save_total_limit={training_args.save_total_limit}, logging_steps={training_args.logging_steps}, eval_strategy={training_args.evaluation_strategy}, bf16={training_args.bf16}")
    print('Trainer built successfully.')

    checkpoint = None
    if training_args.load_weights_from is not None:
        checkpoint = training_args.load_weights_from

    if args.do_train:
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()

        metrics = train_result.metrics
        metrics["train_samples"] = len(tokenized_data['train'])

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if args.do_single_step_eval:
        logger.info("*** Single Step Eval ***")
        metrics = trainer.evaluate(metric_key_prefix="eval", **kwargs)
        metrics["eval_samples"] = len(tokenized_data['eval'])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    if args.do_task_level_eval:
        logger.info("*** Task Level Eval ***")
        predict_results = trainer.predict(
            test_dataset=tokenized_data['test'],
            test_examples=tokenized_data['test'].dataset,
            metric_key_prefix="predict",
            predict_task="task_level_evaluation",
            **kwargs,
        )
        metrics = predict_results.metrics
        metrics["predict_samples"] = len(tokenized_data['test'])
        trainer.log_metrics("predict", metrics)
        trainer.save_metrics("predict", metrics)

    if args.do_rollout_eval:
        logger.info("*** Rollout ***")
        predict_results = trainer.predict(
            test_dataset=tokenized_data['test'],
            test_examples=tokenized_data['test'].dataset,
            metric_key_prefix="predict",
            predict_task="rollout_evaluation",
            **kwargs,
        )
        metrics = predict_results.metrics
        metrics["predict_samples"] = len(tokenized_data['test'])
        trainer.log_metrics("predict", metrics)
        trainer.save_metrics("predict", metrics)
