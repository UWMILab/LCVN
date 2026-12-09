import os
import torch
from transformers import AutoProcessor
from peft import LoraConfig, get_peft_model
from peft.peft_model import PeftModel

from scripts.action_utils import generate_bin_tokens


def _add_action_bin_tokens(processor, training_cfg):
    action_cfg = training_cfg['action_token_generation']
    min_dxy = action_cfg['min_dxy']
    max_dxy = action_cfg['max_dxy']
    min_dyaw = action_cfg['min_dyaw']
    max_dyaw = action_cfg['max_dyaw']
    bin_step = action_cfg['bin_step']

    bin_tokens = []
    bin_tokens += generate_bin_tokens("dx", min_dxy, max_dxy, bin_step)
    bin_tokens += generate_bin_tokens("dy", min_dxy, max_dxy, bin_step)
    bin_tokens += generate_bin_tokens("dyaw", min_dyaw, max_dyaw, bin_step)

    existing_vocab = set(processor.tokenizer.get_vocab().keys())
    new_tokens = [t for t in bin_tokens if t not in existing_vocab]
    if new_tokens:
        processor.tokenizer.add_tokens(new_tokens, special_tokens=True)
    return len(new_tokens)


def load_model(args, training_cfg):
    print("image_seq_length received:", args.image_seq_length)
    model_name = args.model
    model_ckpt_path = args.model_ckpt
    base_model_path = getattr(args, "base_model_path", None) or "leloy/Anole-7b-v0.1-hf"

    if model_name in ['anole']:
        image_token_num = args.image_seq_length

        local_rank = int(
            os.environ.get(
                "LOCAL_RANK",
                args.local_rank if getattr(args, "local_rank", None) is not None else 0,
            )
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

        attn_impl = getattr(args, "attn_implementation", None) or "flash_attention_2"

        if args.use_memory_bank_inference and args.do_task_level_eval and not args.do_train:
            from lcvnuni.memory_bank import MemoryBankAnoleForConditionalGeneration
            print("Loading MemoryBankAnoleForConditionalGeneration for prediction task")
            model = MemoryBankAnoleForConditionalGeneration.from_pretrained(
                base_model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation=attn_impl,
                codebook_sim="mse",
            )
        else:
            from lcvnuni.wrapped_visualizer import AnoleforConditionalGeneration
            model = AnoleforConditionalGeneration.from_pretrained(
                base_model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation=attn_impl,
                codebook_sim="mse",
            )

        is_inference_only = (
            (args.do_single_step_eval or args.do_task_level_eval or args.do_rollout_eval)
            and not args.do_train
            and bool(model_ckpt_path)
        )

        has_ckpt_tokenizer = (
            bool(model_ckpt_path)
            and os.path.isfile(os.path.join(model_ckpt_path, "tokenizer_config.json"))
        )

        if has_ckpt_tokenizer:
            print(f"Loading processor from checkpoint: {model_ckpt_path}")
            processor = AutoProcessor.from_pretrained(
                model_ckpt_path, image_seq_length=image_token_num
            )
        else:
            print(f"Loading processor from base: {base_model_path}")
            processor = AutoProcessor.from_pretrained(
                base_model_path, image_seq_length=image_token_num
            )

        # Clear stale fixed-length padding / max_length serialized into checkpoint tokenizer.json
        processor.tokenizer.init_kwargs.pop("max_length", None)
        if hasattr(processor.tokenizer, "_tokenizer") and hasattr(processor.tokenizer._tokenizer, "no_padding"):
            processor.tokenizer._tokenizer.no_padding()
        if hasattr(processor.tokenizer, "_tokenizer") and hasattr(processor.tokenizer._tokenizer, "no_truncation"):
            processor.tokenizer._tokenizer.no_truncation()

        added_count = _add_action_bin_tokens(processor, training_cfg)
        print(f"Added {added_count} action bin tokens (vocab size={len(processor.tokenizer)}).")

        tokenizer_size = len(processor.tokenizer)
        model_embedding_size = model.get_input_embeddings().weight.shape[0]
        print(f"Tokenizer size: {tokenizer_size}. Base model embedding size: {model_embedding_size}")
        if model_embedding_size != tokenizer_size:
            print("Resizing base model embeddings to match tokenizer size before PEFT wrapping.")
            model.resize_token_embeddings(tokenizer_size)

        processor.tokenizer.padding_side = "left"

        # Monkey patch to ignore 'padding_side' kwarg in tokenizer (workaround for library bug)
        def patched_batch_encode_plus(self, *args_p, **kwargs_p):
            kwargs_p.pop('padding_side', None)
            return self.__original_batch_encode_plus(*args_p, **kwargs_p)

        if not hasattr(processor.tokenizer, '__original_batch_encode_plus'):
            processor.tokenizer.__original_batch_encode_plus = processor.tokenizer._batch_encode_plus
            processor.tokenizer._batch_encode_plus = patched_batch_encode_plus.__get__(processor.tokenizer)

        processor.image_processor.size = {"shortest_edge": 448}
        processor.image_processor.crop_size = {
            "height": 448,
            "width": 448,
        }

        model.config.pad_token_id = processor.tokenizer.pad_token_id

        model.model.vqmodel.config.resolution = processor.image_processor.size["shortest_edge"]
        model.model.vqmodel.quantize.quant_state_dims = [
            model.model.vqmodel.config.resolution
            // 2 ** (len(model.model.vqmodel.config.channel_multiplier) - 1)
        ] * 2

        args.sketch_resolution = model.model.vqmodel.config.resolution
        model.sketch_resolution = (args.sketch_resolution, args.sketch_resolution)
        model.image_token_num = image_token_num

        if torch.cuda.is_available():
            model = model.to(f"cuda:{local_rank}")

        model.get_vis_codebook_sim()

        if is_inference_only:
            print(f"Loading PeftModel for inference from {model_ckpt_path}")
            lora_model = PeftModel.from_pretrained(
                model, model_ckpt_path, is_trainable=False
            )
        else:
            lora_r = getattr(args, "lora_r", 8)
            lora_alpha = getattr(args, "lora_alpha", 16)
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=['q_proj', "k_proj", "v_proj", "o_proj"],
                lora_dropout=0.1,
                bias="none",
                modules_to_save=["embed_tokens", "lm_head"],
            )
            lora_model = get_peft_model(model, config)

        return {
            'processor': processor,
            'model': lora_model,
        }
    else:
        raise ValueError("Unsupported model type.")
