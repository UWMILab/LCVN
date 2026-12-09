import os
import json
import pickle
import torch
import importlib.metadata
import re

from evo.core.trajectory import PoseTrajectory3D
from evo.core import sync
from evo.core import metrics
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation

from transformers import Trainer, Seq2SeqTrainer

from transformers.utils import is_peft_available
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
)

import time
from typing import Any, Dict, List, Optional, Tuple, Union, NamedTuple
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset
from packaging import version
from torch import nn

from PIL import Image

from transformers.deepspeed import is_deepspeed_zero3_enabled
from transformers.file_utils import is_datasets_available

from transformers.trainer_utils import EvalPrediction

from transformers.trainer_utils import PredictionOutput, speed_metrics

from scripts.training_arguments import WrappedSeq2SeqTrainingArguments
from scripts.postprocess_logits_utils import split_token_sequence
import torch.distributed as dist
from scripts.action_utils import generate_bin_tokens, extract_bin_values, DATASET_RANGES, DEFAULT_RANGES, action_to_text, get_dataset_ranges_by_path, wrap_angle_rad
from lcvnuni.memory_bank import MemoryBankAnoleForConditionalGeneration
from scripts.prompt_builder import build_instruction_prompt
from scripts.metrics import coords_to_evo_traj, eval_ate_rpe, ImageMetricsCalculator


_is_torch_generator_available = False
if version.parse(torch.__version__) >= version.parse("1.6"):
    _is_torch_generator_available = True
    _is_native_amp_available = True
    from torch.cuda.amp import autocast


from torch.utils.data import DataLoader, Dataset
from transformers.integrations.deepspeed import deepspeed_init
from transformers.trainer_utils import (
    EvalLoopOutput,
    PredictionOutput,
    has_length,
    speed_metrics,
)
from transformers.trainer_pt_utils import (
    EvalLoopContainer,
    IterableDatasetShard,
    find_batch_size
)
from transformers.utils import (
    is_peft_available,
    logging,
)


logger = logging.get_logger(__name__)


class MetricEvalPrediction(NamedTuple):
    predictions: List[dict]
    items: List[dict]
    sketches: Union[List[str], np.ndarray]     # the file path for the sketch


class EvalLoopOutput(NamedTuple):
    predictions: Union[np.ndarray, Tuple[np.ndarray]]
    label_ids: Optional[Union[np.ndarray, Tuple[np.ndarray]]]
    metrics: Optional[Dict[str, float]]
    num_samples: Optional[int]


class PredictionOutput(NamedTuple):
    predictions: Union[np.ndarray, Tuple[np.ndarray]]
    sketches: Optional[Union[np.ndarray, Tuple[np.ndarray]]]
    label_ids: Optional[Union[np.ndarray, Tuple[np.ndarray]]]
    metrics: Optional[Dict[str, float]]


if is_peft_available():
    from peft import PeftModel


def _is_peft_model(model):
    if is_peft_available():
        classes_to_check = (PeftModel,) if is_peft_available() else ()
        if version.parse(importlib.metadata.version("peft")) >= version.parse("0.7.0"):
            from peft import PeftMixedModel

            classes_to_check = (*classes_to_check, PeftMixedModel)
        return isinstance(model, classes_to_check)
    return False

def get_concat_h(im1, im2):
    # resize the image first wo the same height
    height = im1.height
    ratio = im1.height / im2.height
    im2_width = int(im2.width * ratio)
    im2 = im2.resize((im2_width, height))

    dst = Image.new('RGB', (im1.width + im2.width, im1.height))
    dst.paste(im1, (0, 0))
    dst.paste(im2, (im1.width, 0))
    return dst

class MemoryBankManager:
    def __init__(self, model: nn.Module, trainer, use_memory_bank_inference: bool):
        self.model = model
        self.trainer = trainer # To access is_world_process_zero
        self.is_enabled = use_memory_bank_inference
        self.current_step = 0
    
    def is_world_process_zero(self):
        """Helper method to access the trainer's is_world_process_zero."""
        return self.trainer.is_world_process_zero()

    def setup_for_trajectory(self, traj_dirname: str):
        """Prepares the memory bank for a new trajectory."""
        if not self.is_enabled:
            return

        # Reset memory bank for each trajectory to ensure independence
        if hasattr(self.model, 'reset_memory_bank'):
            self.model.reset_memory_bank()
            if self.is_world_process_zero():
                print(f"  Intra-step memory bank reset for trajectory {traj_dirname}")
        elif hasattr(self.model, 'memory_bank_initialized'):
            # Fallback: manually reset memory bank state
            self.model.memory_bank_initialized = False
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'model') and hasattr(self.model.model.model, 'layers'):
                for layer in self.model.model.model.layers:
                    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'reset_memory_bank'):
                        layer.self_attn.reset_memory_bank()
            if self.is_world_process_zero():
                print(f"  Fallback intra-step memory bank reset for trajectory {traj_dirname}")
        
        # Reset global cross-step memory bank for each trajectory
        if hasattr(self.model, 'reset_global_memory_bank'):
            self.model.reset_global_memory_bank()
            if self.is_world_process_zero():
                print(f"  Cross-step memory bank reset for trajectory {traj_dirname}")
        
        # Enable global memory bank functionality
        if hasattr(self.model, 'enable_global_memory_bank'):
            self.model.enable_global_memory_bank()
            if self.is_world_process_zero():
                print(f"  Global memory bank enabled for trajectory {traj_dirname}")
        
        # Enable memory bank functionality if available
        if hasattr(self.model, 'enable_memory_bank'):
            self.model.enable_memory_bank()
            if self.is_world_process_zero():
                print(f"  Memory bank functionality enabled for trajectory {traj_dirname}")
        
        self.current_step = 0

    def start_new_step(self):
        """Prepares for a new step within a trajectory."""
        if not self.is_enabled:
            return
        
        self.current_step += 1
        if self.is_world_process_zero():
            print(f"\n=== Step {self.current_step} Action Prediction Substep ===")
        
        # Reset intra memory bank for action prediction substep (but keep cross memory bank)
        if hasattr(self.model, 'reset_memory_bank'):
            self.model.reset_memory_bank()
            if self.is_world_process_zero():
                print(f"  Step {self.current_step}: intra memory bank reset for action prediction")
    
    def get_action_kwargs(self, action_inputs, action_gen_kwargs, step):
        if not self.is_enabled:
            return action_gen_kwargs
        
        # Check for memory bank initialization (third pair of 8197 and 8196 tokens)
        input_ids_list = action_inputs['input_ids'][0].tolist()
        # Always try to initialize memory bank for each step (intra-step memory bank)
        if hasattr(self.model, 'initialize_memory_bank') and not getattr(self.model, 'memory_bank_initialized', False):
            
            # Count pairs of 8197 and 8196 tokens
            pairs_count = 0
            i = 0
            while i < len(input_ids_list) - 1:
                if input_ids_list[i] == 8197:
                    for j in range(i + 1, len(input_ids_list)):
                        if input_ids_list[j] == 8196:
                            pairs_count += 1
                            i = j
                            break
                    else:
                        break
                i += 1
              
            # Initialize memory bank if we have at least 3 pairs, or fallback to any image tokens
            should_initialize = False
            init_method = ""
            
            if pairs_count >= 2:
                should_initialize = True
                init_method = f"special token pairs (found {pairs_count})"
            
            if should_initialize:
                if self.is_world_process_zero():
                    print(f"  Step {step+1}: Initializing memory bank using {init_method}")

                # try:
                self.model.initialize_memory_bank(
                    input_ids=action_inputs['input_ids'],
                    pixel_values=action_inputs['pixel_values'],
                    attention_mask=action_inputs['attention_mask']
                )
                if self.is_world_process_zero():
                    print(f"  Step {step+1}: Memory bank initialization completed successfully")
                    # Print memory bank storage details if available
                    if hasattr(self.model, 'model') and hasattr(self.model.model, 'model') and hasattr(self.model.model.model, 'layers'):
                        for layer_idx, layer in enumerate(self.model.model.model.layers):
                            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'stored_keys'):
                                if layer.self_attn.stored_keys is not None:
                                    print(f"    - Layer {layer_idx}: Stored keys shape: {layer.self_attn.stored_keys.shape}")
                                    print(f"    - Layer {layer_idx}: Stored values shape: {layer.self_attn.stored_values.shape}")
                                    print(f"    - Layer {layer_idx}: Memory bank storage size: {layer.self_attn.stored_keys.numel() + layer.self_attn.stored_values.numel()} elements")
                # except Exception as e:
                #     if self.is_world_process_zero():
                #         print(f"  Warning: Memory bank initialization failed: {e}")
            else:
                if self.is_world_process_zero():
                    print(f"  Step {step+1}: Warning - No suitable tokens found for memory bank initialization")
        
        # Print memory bank usage details before generation
        if hasattr(self.model, 'memory_bank_initialized') and self.model.memory_bank_initialized:
            if self.is_world_process_zero():
                print(f"  Step {step+1}: Using memory bank for action generation")

                # Print stored K,V sizes if available
                if hasattr(self.model, 'model') and hasattr(self.model.model, 'model') and hasattr(self.model.model.model, 'layers'):
                    for layer_idx, layer in enumerate(self.model.model.model.layers):
                        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'stored_keys'):
                            if layer.self_attn.stored_keys is not None:
                                print(f"    - Layer {layer_idx}: Using stored K shape: {layer.self_attn.stored_keys.shape}")
                                print(f"    - Layer {layer_idx}: Using stored V shape: {layer.self_attn.stored_values.shape}")
        
        with torch.amp.autocast(device_type='cuda', dtype=self.model.dtype):
            # Two-phase action generation with memory bank
            action_gen_kwargs_with_memory = action_gen_kwargs.copy()
            # Remove any existing memory bank parameters to avoid conflicts
            action_gen_kwargs_with_memory.pop('use_memory_bank', None)
            action_gen_kwargs_with_memory.pop('is_memory_bank_init', None)
            action_gen_kwargs_with_memory.pop('current_step', None)
            action_gen_kwargs_with_memory.pop('current_substep', None)
            action_gen_kwargs_with_memory.pop('use_global_memory_bank', None)
            
            # Use global memory bank if we have previous steps (current_step > 1)
            use_global_mb = self.current_step > 1
            
            # Phase 1: Initialize memory bank (dummy generation to extract K,V)
            init_kwargs = action_gen_kwargs_with_memory.copy()
            init_kwargs.update({
                'use_memory_bank': True,
                'is_memory_bank_init': True,  # Initialize memory bank
                'current_step': self.current_step,
                'current_substep': 'action',
                'use_global_memory_bank': False,  # Don't use global during init
                'max_new_tokens': 1  # Minimal generation for initialization
            })
            
            if self.is_world_process_zero():
                print(f"  Step {step+1}: Memory bank initialization phase")
            _ = self.model.generate(**action_inputs, **init_kwargs)
            
            # Phase 2: Actual action generation using initialized memory bank
            gen_kwargs = action_gen_kwargs_with_memory.copy()
            gen_kwargs.update({
                'use_memory_bank': True,
                'is_memory_bank_init': False,  # Use existing memory bank
                'current_step': self.current_step,
                'current_substep': 'action',
                'use_global_memory_bank': use_global_mb
            })
            
            if self.is_world_process_zero():
                print(f"  Step {step+1}: Action generation using memory bank (global: {use_global_mb})")
            return gen_kwargs
            
    def get_viz_kwargs(self, viz_inputs, viz_gen_kwargs, step):
        if not self.is_enabled:
            return viz_gen_kwargs
        if self.is_world_process_zero():
            print(f"\n=== Step {self.current_step} Visualization Substep ===")
        
        
        with torch.amp.autocast(device_type='cuda', dtype=self.model.dtype):
            # Enable memory bank for visualization generation
            viz_gen_kwargs_with_memory = viz_gen_kwargs.copy()
            # Use global memory bank for visualization (always available since we're in step >= 1)
            use_global_mb_viz = self.current_step >= 1
            viz_gen_kwargs_with_memory.update({
                'use_memory_bank': True,
                'is_memory_bank_init': False,  # Use existing memory bank for visualization
                'current_step': self.current_step,
                'current_substep': 'visualization',
                'use_global_memory_bank': use_global_mb_viz
            })
            return viz_gen_kwargs_with_memory

    def store_step_memory(self):
        """Stores the current step's K,V pairs into the global memory bank."""
        if not self.is_enabled:
            return
            
        # Store current step's intra-step K,V to global cross-step memory bank
        # This happens after both action prediction and visualization substeps are completed
        if hasattr(self.model, 'store_to_global_memory_bank'):
            self.model.store_to_global_memory_bank(self.current_step)
            if self.is_world_process_zero():
                print(f"  Step {self.current_step}: Stored intra-step K,V to global memory bank")
    
                if hasattr(self.model, 'model') and hasattr(self.model.model, 'model') and hasattr(self.model.model.model, 'layers'):
                    for layer_idx, layer in enumerate(self.model.model.model.layers):
                        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'global_stored_keys'):
                            if len(layer.self_attn.global_stored_keys) > 0:
                                print(f"    - Layer {layer_idx}: Global memory bank now has {len(layer.self_attn.global_stored_keys)} steps")
                                print(f"    - Layer {layer_idx}: Latest stored K shape: {layer.self_attn.global_stored_keys[-1].shape}")
                                print(f"    - Layer {layer_idx}: Latest stored V shape: {layer.self_attn.global_stored_values[-1].shape}")
                                break  # Only print for first layer to avoid spam



class CustomizeSeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(
            self, 
            evaluator,
            *args: WrappedSeq2SeqTrainingArguments,
            eval_examples: Optional[Dataset] = None,
            ignore_pad_token_for_loss: bool = True,
            wandb_run_dir: Optional[str] = None,
            image_loss_func: Optional[torch.nn.Module],
            action_cfg: Optional[Dict] = None,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.evaluator = evaluator
        self.eval_examples = eval_examples
        self.compute_metrics = self._compute_metrics
        self.ignore_pad_token_for_loss = ignore_pad_token_for_loss
        self.wandb_run_dir = wandb_run_dir

        self.image_loss_func = image_loss_func

        if action_cfg:
            self.action_cfg = action_cfg
        else:
            print("[WARNING] action_cfg not provided to Trainer. Using default values for loss calculation.")
            self.action_cfg = {
                'min_dxy': -2.46, 'max_dxy': 2.46,
                'min_dyaw': -3.15, 'max_dyaw': 3.15,
                'bin_step': 0.01
            }

        # Precompute static token ID lists once (cached per-device in compute_loss)
        dx_tokens = generate_bin_tokens("dx", self.action_cfg['min_dxy'], self.action_cfg['max_dxy'], self.action_cfg['bin_step'])
        dy_tokens = generate_bin_tokens("dy", self.action_cfg['min_dxy'], self.action_cfg['max_dxy'], self.action_cfg['bin_step'])
        dyaw_tokens = generate_bin_tokens("dyaw", self.action_cfg['min_dyaw'], self.action_cfg['max_dyaw'], self.action_cfg['bin_step'])
        self._dx_id_list = list(set(self.tokenizer.tokenizer.convert_tokens_to_ids(dx_tokens)))
        self._dy_id_list = list(set(self.tokenizer.tokenizer.convert_tokens_to_ids(dy_tokens)))
        self._dyaw_id_list = list(set(self.tokenizer.tokenizer.convert_tokens_to_ids(dyaw_tokens)))
        self._cached_vocab_tensors = {}
        self._last_bc_loss = None
        self._last_discrepancy_loss = None
    
    def evaluate(
            self,
            eval_dataset: Optional[Dataset] = None,
            eval_examples: Optional[Dataset] = None,
            ignore_keys: Optional[List[str]] = None,
            metric_key_prefix: str = "eval",
            **gen_kwargs,
            # max_length: Optional[int] = None,
            # max_time: Optional[int] = None,
            # num_beams: Optional[int] = None,
    ) -> Dict[str, float]:
        gen_kwargs = gen_kwargs.copy()

        # training args
        if (
            gen_kwargs.get("max_length") is None
            and gen_kwargs.get("max_new_tokens") is None
            and self.args.generation_max_length is not None
        ):
            gen_kwargs["max_length"] = self.args.generation_max_length
        if (
            gen_kwargs.get("max_length") is None
            and gen_kwargs.get("max_new_tokens") is None
            and self.args.generation_max_new_tokens is not None
        ):
            gen_kwargs["max_new_tokens"] = self.args.generation_max_new_tokens
        
        if gen_kwargs.get("num_beams") is None and self.args.generation_num_beams is not None:
            gen_kwargs["num_beams"] = self.args.generation_num_beams
        
        if hasattr(self.args, 'customize_gen_stopping_criteria'):
            if self.args.customize_gen_stopping_criteria:
                gen_kwargs['stopping_criteria'] = self.args.customize_gen_stopping_criteria
        
        # We don't want to drop samples in general
        self.gather_function = self.accelerator.gather
        self._gen_kwargs = gen_kwargs

        # memory metrics - must set up as early as possible
        self._memory_tracker.start()

        eval_dataset = self.eval_dataset if eval_dataset is None else eval_dataset

        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        eval_examples = self.eval_examples if eval_examples is None else eval_examples
        start_time = time.time()

        # Temporarily disable metric computation, we will do it in the loop here.
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        try:
            output = self.evaluation_loop(
                eval_dataloader,
                description="Evaluation",
                prediction_loss_only=True if compute_metrics is None else None,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        finally:
            self.compute_metrics = compute_metrics
        
        if self.compute_metrics:
            print("self.compute_metrics exists, type:", type(self.compute_metrics))


        if eval_examples is not None and eval_dataset is not None and self.compute_metrics is not None:
            eval_preds = self._post_process_function(
                eval_examples,
                output.predictions,
                "eval_{}".format(self.state.epoch)
            )
            summary = self.compute_metrics(eval_preds, section="dev", finish=True)
            # output.metrics.update(summary)
            if summary is not None:
                output.metrics.update(summary)
            else:
                print("[Warning] compute_metrics returned None — skipping metric update.")

        n_samples = len(eval_dataset if eval_dataset is not None else self.eval_dataset)
        output.metrics.update(speed_metrics(metric_key_prefix, start_time, n_samples))

        # Prefix all keys with metric_key_prefix + '_'
        for key in list(output.metrics.keys()):
            if not key.startswith(f"{metric_key_prefix}_"):
                output.metrics[f"{metric_key_prefix}_{key}"] = output.metrics.pop(key)

        self.log(output.metrics)

        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, output.metrics)

        self._memory_tracker.stop_and_update_metrics(output.metrics)

        return output.metrics
    
    def predict(
            self,
            test_dataset: Optional[Dataset],
            test_examples: Optional[Dataset],
            ignore_keys: Optional[List[str]] = None,
            metric_key_prefix: str = "eval",
            predict_task: Optional[str] = None,
            **gen_kwargs
            # max_length: Optional[int] = None,
            # max_time: Optional[int] = None,
            # num_beams: Optional[int] = None,
    ) -> PredictionOutput:
        gen_kwargs = gen_kwargs.copy()

        # training args
        if (
            gen_kwargs.get("max_length") is None
            and gen_kwargs.get("max_new_tokens") is None
            and self.args.generation_max_length is not None
        ):
            gen_kwargs["max_length"] = self.args.generation_max_length
        if (
            gen_kwargs.get("max_length") is None
            and gen_kwargs.get("max_new_tokens") is None
            and self.args.generation_max_new_tokens is not None
        ):
            gen_kwargs["max_new_tokens"] = self.args.generation_max_new_tokens

        if gen_kwargs.get("num_beams") is None and self.args.generation_num_beams is not None:
            gen_kwargs["num_beams"] = self.args.generation_num_beams
        # We don't want to drop samples in general
        self.gather_function = self.accelerator.gather
        self._gen_kwargs = gen_kwargs

        
        if test_examples and test_examples[0].get('train_task') == 'task_level_evaluation':
            if predict_task == "task_level_evaluation":
                metrics = self.task_level_evaluation_loop(test_dataset, test_examples, metric_key_prefix)
            if predict_task == "rollout_evaluation":
                metrics = self.run_gt_action_rollout(test_dataset, test_examples, metric_key_prefix)
            return PredictionOutput(predictions=None, sketches=None, label_ids=None, metrics=metrics)

        # memory metrics - must set up as early as possible
        self._memory_tracker.start()

        test_dataloader = self.get_test_dataloader(test_dataset)
        start_time = time.time()

        # Temporarily disable metric computation, we will do it in the loop here.
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        try:
            output = self.evaluation_loop(
                test_dataloader,
                description="Prediction",
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        finally:
            self.compute_metrics = compute_metrics


        if self.compute_metrics is not None:
            eval_preds = self._post_process_function(
                test_examples,
                output.predictions,
                metric_key_prefix
            )
            output.metrics.update(self.compute_metrics(eval_preds, section="test", finish=True))

        output.metrics.update(speed_metrics(metric_key_prefix, start_time, len(test_dataset)))

        # Prefix all keys with metric_key_prefix + '_'
        for key in list(output.metrics.keys()):
            if not key.startswith(f"{metric_key_prefix}_"):
                output.metrics[f"{metric_key_prefix}_{key}"] = output.metrics.pop(key)

        self.log(output.metrics)

        self._memory_tracker.stop_and_update_metrics(output.metrics)

        return output

    def _post_process_function(
            self, 
            examples: Dataset, 
            predictions: np.ndarray, 
            # sketches: np.ndarray, 
            stage: str
    ) -> MetricEvalPrediction:
        # assert isinstance(examples, Dataset)
        if self.args.local_rank <= 0:
            print("*"*20)
            print(len(predictions))
            print(len(examples))
            print("*"*20)
        
        unwrapped = self.accelerator.unwrap_model(self.model)
        base_anole = unwrapped.model if _is_peft_model(unwrapped) else unwrapped
        tokens = []
        sketches = []
        for r_ids in predictions:
            generated_results = split_token_sequence(
                tokens=torch.tensor(r_ids).unsqueeze(0).to(base_anole.device),
                image_seq_length=base_anole.image_token_num,
                boi=base_anole.config.boi_token_id,
                eoi=base_anole.config.eoi_token_id,
                max_length=predictions.shape[-1],
                pad_token_id=base_anole.config.pad_token_id,
            )
            tokens.append(generated_results['texts'])
            if generated_results["images"]:
                generated_imgs = torch.cat(generated_results["images"], dim=0).to(base_anole.device)
                generated_imgs = base_anole.decode_image_tokens(generated_imgs)
                generated_imgs = self.tokenizer.postprocess_pixel_values(generated_imgs)
            else:
                generated_imgs = None
            sketches.append(generated_imgs)
        
        predictions = torch.cat(tokens, dim=0)

        predictions[predictions == -100] = self.tokenizer.tokenizer.pad_token_id

        predictions = self.tokenizer.batch_decode(predictions, skip_special_tokens=False)

        predictions = [i.split("<reserved08706>")[0] for i in predictions]

        sketch_dir = f"{self.args.output_dir}/sketch_{stage}"

        # Save locally.
        if self.is_world_process_zero():
            with open(f"{self.args.output_dir}/predictions_{stage}.json", "w") as f:
                json.dump(
                    [dict(
                        **{
                            "idx": examples[idx]['idx'],
                            "prediction": predictions[idx],
                            "text": examples[idx]["input_text"],
                            "labels": examples[idx]['label_text'],
                            "predicted_sketch_paths": [os.path.join(sketch_dir, rf"{str(examples[idx]['idx'])}_{i}_{stage}.png") for i in range(len(sketches[idx]))] if sketches[idx] is not None else None, 
                            "label_img_paths": examples[idx]['label_img_paths'],
                            "input_img_paths": examples[idx]['input_img_paths']
                        }
                        ) for idx in range(len(examples))],
                    f,
                    indent=4,
                )
        
            if stage.startswith("eval"):
                
                if not os.path.exists(sketch_dir):
                    os.mkdir(sketch_dir)
                
                sketch_files = []
                for idx in range(len(examples)):
                    sketches_per_item = sketches[idx]
                    sketch_files_per_item = []
                    if sketches_per_item is not None:
                        for i in range(len(sketches_per_item)):
                            file_path = os.path.join(sketch_dir, rf"{str(examples[idx]['idx'])}_{i}_{stage}.png")
                            tensor_img = sketches_per_item[i, :, :, :]
                            print(f"[DEBUG] tensor_img.shape: {tensor_img.shape}")  # (C, H, W)

                            np_img = tensor_img.cpu().detach().to(torch.uint8).numpy()
                            np_img = np.transpose(np_img, (1, 2, 0))  # (H, W, C)
                            print(f"[DEBUG] np_img.shape: {np_img.shape}")

                            img = Image.fromarray(np_img.astype(np.uint8))
                            print(f"[DEBUG] PIL image size: {img.size}")  # (W, H)

                            if len(examples[idx]["label_imgs"]) != 0:
                                concat_img = get_concat_h(im1=examples[idx]["label_imgs"][-1], im2=img)
                                concat_img = get_concat_h(im1=examples[idx]['input_imgs'][-1], im2=concat_img)
                            else:
                                concat_img = img
                            concat_img.save(file_path)

                            sketch_files_per_item.append(file_path)

                    sketch_files.append(sketch_files_per_item)

        # Save to wandb.
        if self.wandb_run_dir and self.is_world_process_zero():
            with open(f"{self.wandb_run_dir}/predictions_{stage}.json", "w") as f:
                json.dump(
                    [dict(
                        **{
                            "idx": examples[idx]['idx'],
                            "prediction": predictions[idx],
                            "text": examples[idx]["input_text"],
                            "labels": examples[idx]['label_text'],
                            "predicted_sketch_paths": [os.path.join(sketch_dir, rf"{str(examples[idx]['idx'])}_{i}_{stage}.png") for i in range(len(sketches[idx]))] if sketches[idx] is not None else None, 
                            "label_img_path": examples[idx]['label_img_paths'],
                            "input_img_path": examples[idx]['input_img_paths']
                        }
                        ) for idx in range(len(examples))],
                    f,
                    indent=4,
                )
        if not self.is_world_process_zero():
            sketch_files = []
            for idx in range(len(examples)):
                sketches_per_item = sketches[idx]
                sketch_files_per_item = []
                if sketches_per_item is not None:
                    for i in range(len(sketches_per_item)):
                        file_path = os.path.join(sketch_dir, rf"{str(examples[idx]['idx'])}_{i}_{stage}.png")
                        sketch_files_per_item.append(file_path)
                sketch_files.append(sketch_files_per_item)

        return MetricEvalPrediction(predictions=predictions, sketches=sketches, items=[examples[idx] for idx in range(len(examples))])

    def _compute_metrics(self, eval_prediction: MetricEvalPrediction, section, finish=False) -> dict:
        return self.evaluator.evaluate(eval_prediction.predictions, eval_prediction.items, eval_prediction.sketches, section, finish=finish)


    def log(self, logs: Dict[str, float]) -> None:
        if "loss" in logs:
            if getattr(self, "_last_bc_loss", None) is not None and "bc_loss" not in logs:
                logs["bc_loss"] = round(self._last_bc_loss, 4)
            if getattr(self, "_last_discrepancy_loss", None) is not None and "discrepancy_loss" not in logs:
                logs["discrepancy_loss"] = round(self._last_discrepancy_loss, 4)
        super().log(logs)

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        # if self.label_smoother is not None and "labels" in inputs:
        if "labels" in inputs:
            labels = inputs.pop("labels")
            if "img_label" in inputs:
                img_label = inputs.pop("img_label")
            else:
                img_label = None
        else:
            labels = None
        outputs = model(**inputs, output_hidden_states=True)

        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        # text-wise loss
        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values() or model_name.endswith('ConditionalGeneration'):
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)

            dev = labels.device
            if dev not in self._cached_vocab_tensors:
                self._cached_vocab_tensors[dev] = {
                    "dx": torch.tensor(self._dx_id_list, device=dev, dtype=torch.long),
                    "dy": torch.tensor(self._dy_id_list, device=dev, dtype=torch.long),
                    "dyaw": torch.tensor(self._dyaw_id_list, device=dev, dtype=torch.long),
                    "bpe": torch.tensor(unwrapped_model.model.bpe_indices, device=dev, dtype=torch.long),
                }
            vt = self._cached_vocab_tensors[dev]

            logits = outputs.logits[:, :-1, :].contiguous().view(-1, outputs.logits.shape[-1])
            labels_shifted = labels[:, 1:].contiguous().view(-1)

            def compute_bin_ce(bin_ids_tensor):
                mask = torch.isin(labels_shifted, bin_ids_tensor)
                if mask.any():
                    return nn.CrossEntropyLoss()(logits[mask], labels_shifted[mask])
                return None

            dx_loss = compute_bin_ce(vt["dx"])
            dy_loss = compute_bin_ce(vt["dy"])
            dyaw_loss = compute_bin_ce(vt["dyaw"])

            loss_components = [l for l in [dx_loss, dy_loss, dyaw_loss] if l is not None]
            if loss_components:
                bc_loss = sum(loss_components) / len(loss_components)
                loss += bc_loss
                self._last_bc_loss = float(bc_loss.detach())

        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
 
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
 
        dev = labels.device
        if dev not in self._cached_vocab_tensors:
            self._cached_vocab_tensors[dev] = {
                "dx": torch.tensor(self._dx_id_list, device=dev, dtype=torch.long),
                "dy": torch.tensor(self._dy_id_list, device=dev, dtype=torch.long),
                "dyaw": torch.tensor(self._dyaw_id_list, device=dev, dtype=torch.long),
                "bpe": torch.tensor(unwrapped_model.model.bpe_indices, device=dev, dtype=torch.long),
            }
        image_mask = torch.isin(labels, self._cached_vocab_tensors[dev]["bpe"])

        if torch.any(image_mask) and self.image_loss_func:
            # use image_mask to retrieve image tokens from labels and logits distribution from output.logits as well
            image_labels = labels[image_mask]
            image_logits = outputs.logits[:, :-1, :][image_mask[:, 1:], :]

            # for image tokens in the labels, we use model.model.model.convert_bpe2img_tokens to convert it back to visual token indices
            vis_img_tokens = unwrapped_model.model.model.convert_bpe2img_tokens(image_labels)
            # for logits distributions from outputs.logits, we retrieve the corresponding indices from 60k dimensions 1) using torch matmul or 2) just retrieve
            image_probs = torch.nn.functional.softmax(image_logits[:, unwrapped_model.model.bpe_indices], dim=-1)

            label_one_hot = torch.nn.functional.one_hot(vis_img_tokens.reshape(-1).to(torch.int64), num_classes=unwrapped_model.model.model.vqmodel.quantize.embedding.weight.shape[0]).to(torch.bfloat16)
            label_sim_matrix = torch.matmul(label_one_hot.to(unwrapped_model.device), unwrapped_model.model.codebook_sim_matrix)
            discrepancy_loss = torch.mean(torch.sum(label_sim_matrix * image_probs.to(torch.bfloat16), -1))
            # print(f"[DEBUG] discrepancy_loss: {discrepancy_loss}")

            loss += discrepancy_loss
            
            self._last_discrepancy_loss = float(discrepancy_loss.detach())


        return (loss, outputs) if return_outputs else loss

    
    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Perform an evaluation step on `model` using `inputs`.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to evaluate.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.
            prediction_loss_only (`bool`):
                Whether or not to return the loss only.
            gen_kwargs:
                Additional `generate` specific kwargs.

        Return:
            Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]: A tuple with the loss, logits and
            labels (each being optional).
        """

        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
            )

        has_labels = "labels" in inputs
        inputs = self._prepare_inputs(inputs)

        if len(gen_kwargs) == 0 and hasattr(self, "_gen_kwargs"):
            gen_kwargs = self._gen_kwargs.copy()

        if gen_kwargs.get("max_length") is None and gen_kwargs.get("max_new_tokens") is None:
            gen_kwargs["max_length"] = self.model.config.max_length
        gen_kwargs["num_beams"] = (
            gen_kwargs["num_beams"] if gen_kwargs.get("num_beams") is not None else self.model.config.num_beams
        )
        default_synced_gpus = True if is_deepspeed_zero3_enabled() else False
        gen_kwargs["synced_gpus"] = (
            gen_kwargs["synced_gpus"] if gen_kwargs.get("synced_gpus") is not None else default_synced_gpus
        )

        # If the `decoder_input_ids` was created from `labels`, evict the former, so that the model can freely generate
        # (otherwise, it would continue generating from the padded `decoder_input_ids`)
        if (
            "labels" in inputs
            and "decoder_input_ids" in inputs
            and inputs["labels"].shape == inputs["decoder_input_ids"].shape
        ):
            inputs = {k: v for k, v in inputs.items() if k != "decoder_input_ids"}

        if "pixel_values" in inputs:
            model_dtype = next(model.parameters()).dtype
            inputs["pixel_values"] = inputs["pixel_values"].to(model_dtype)

            if inputs["pixel_values"].ndim == 5:
                # [1, 3, 3, 448, 448] -> [1, 3, 448, 448]
                inputs["pixel_values"] = inputs["pixel_values"][:, 0, :, :, :]

        if hasattr(self.model, "image_decoder"):
            generated_tokens, generated_sketch = self.model.generate(**inputs, **gen_kwargs)
        else:
            generated_tokens = self.model.generate(**inputs, **gen_kwargs)
            generated_sketch = None
        
        print(f"  Generated tokens: {generated_tokens}")

        if hasattr(self.model, "image_postprocess"):
            if self.model.image_postprocess and generated_sketch is not None:
                generated_sketch["sketch"] = self.tokenizer.postprocess_pixel_values(generated_sketch["sketch"])
        
        if hasattr(generated_tokens, "sequences"):
            generated_tokens = generated_tokens.sequences

        if self.model.generation_config._from_model_config:
            self.model.generation_config._from_model_config = False

        # Retrieves GenerationConfig from model.generation_config
        gen_config = self.model.generation_config
        # in case the batch is shorter than max length, the output should be padded
        if generated_tokens.shape[-1] < gen_config.max_length:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_length)
        elif gen_config.max_new_tokens is not None and generated_tokens.shape[-1] < gen_config.max_new_tokens + 1:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_new_tokens + 1)

        with torch.no_grad():
            if has_labels:
                loss = self.compute_loss(
                    model=self.model,
                    inputs=inputs,
                    return_outputs=False
                )
            else:
                loss = None

        if self.args.prediction_loss_only:
            return loss, None, None

        if has_labels:
            labels = inputs["labels"]
            if labels.shape[-1] < gen_config.max_length:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_length)
            elif gen_config.max_new_tokens is not None and labels.shape[-1] < gen_config.max_new_tokens + 1:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_new_tokens + 1)
        else:
            labels = None

        if generated_sketch is not None:
            return loss, (generated_tokens, generated_sketch), labels
        else:
            return loss, generated_tokens, labels
    

    def evaluation_loop(
        self,
        dataloader: DataLoader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> EvalLoopOutput:
        """
        Prediction/evaluation loop, shared by `Trainer.evaluate()` and `Trainer.predict()`.

        Works both with or without labels.
        """
        args = self.args

        prediction_loss_only = prediction_loss_only if prediction_loss_only is not None else args.prediction_loss_only

        # if eval is called w/o train, handle model prep here
        if self.is_deepspeed_enabled and self.deepspeed is None:
            _, _ = deepspeed_init(self, num_training_steps=0, inference=True)

        model = self._wrap_model(self.model, training=False, dataloader=dataloader)

        if len(self.accelerator._models) == 0 and model is self.model:
            model = (
                self.accelerator.prepare(model)
                if self.is_deepspeed_enabled
                else self.accelerator.prepare_model(model, evaluation_mode=True)
            )

            if self.is_fsdp_enabled:
                self.model = model

            # for the rest of this function `model` is the outside model, whether it was wrapped or not
            if model is not self.model:
                self.model_wrapped = model

            # backward compatibility
            if self.is_deepspeed_enabled:
                self.deepspeed = self.model_wrapped

        # if full fp16 or bf16 eval is wanted and this ``evaluation`` or ``predict`` isn't called
        # while ``train`` is running, cast it to the right dtype first and then put on device
        if not self.is_in_train:
            if args.fp16_full_eval:
                model = model.to(dtype=torch.float16, device=args.device)
            elif args.bf16_full_eval:
                model = model.to(dtype=torch.bfloat16, device=args.device)

        batch_size = self.args.eval_batch_size

        logger.info(f"\n***** Running {description} *****")
        if has_length(dataloader):
            logger.info(f"  Num examples = {self.num_examples(dataloader)}")
        else:
            logger.info("  Num examples: Unknown")
        logger.info(f"  Batch size = {batch_size}")

        model.eval()

        self.callback_handler.eval_dataloader = dataloader
        # Do this before wrapping.
        eval_dataset = getattr(dataloader, "dataset", None)

        if args.past_index >= 0:
            self._past = None

        # Initialize containers
        all_losses = EvalLoopContainer(self.args.eval_do_concat_batches, padding_index=-100)
        all_preds = EvalLoopContainer(self.args.eval_do_concat_batches, padding_index=-100)
        all_labels = EvalLoopContainer(self.args.eval_do_concat_batches, padding_index=-100)
        all_inputs = EvalLoopContainer(self.args.eval_do_concat_batches, padding_index=-100)

        metrics = None

        # Will be useful when we have an iterable dataset so don't know its length.
        observed_num_examples = 0

        # Main evaluation loop
        for step, inputs in enumerate(dataloader):
            # Update the observed num examples
            observed_batch_size = find_batch_size(inputs)
            if observed_batch_size is not None:
                observed_num_examples += observed_batch_size
                # For batch samplers, batch_size is not known by the dataloader in advance.
                if batch_size is None:
                    batch_size = observed_batch_size

            # Prediction step
            losses, logits, labels = self.prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

            main_input_name = getattr(self.model, "main_input_name", "input_ids")
            inputs_decode = self._prepare_input(inputs[main_input_name]) if args.include_inputs_for_metrics else None

            # comment it for now
            # if is_torch_xla_available():
            #     xm.mark_step()

            # Update containers
            if losses is not None:
                losses = self.gather_function((losses.repeat(batch_size)))
                all_losses.add(losses)
            if inputs_decode is not None:
                inputs_decode = self.accelerator.pad_across_processes(inputs_decode, dim=1, pad_index=-100)
                inputs_decode = self.gather_function((inputs_decode))
                if not self.args.batch_eval_metrics or description == "Prediction":
                    all_inputs.add(inputs_decode)
            if logits is not None:
                logits = self.accelerator.pad_across_processes(logits, dim=1, pad_index=-100)
                if self.preprocess_logits_for_metrics is not None:
                    logits = self.preprocess_logits_for_metrics(logits, labels)
                logits = self.gather_function((logits))
                if not self.args.batch_eval_metrics or description == "Prediction":
                    all_preds.add(logits)
            if labels is not None:
                labels = self.accelerator.pad_across_processes(labels, dim=1, pad_index=-100)
                labels = self.gather_function((labels))
                if not self.args.batch_eval_metrics or description == "Prediction":
                    all_labels.add(labels)
        
            self.control = self.callback_handler.on_prediction_step(args, self.state, self.control)

            # calculate the metric in a post-hoc way
            if self.args.batch_eval_metrics:

                del losses, logits, labels, inputs

                torch.cuda.empty_cache()

            # Gather all tensors and put them back on the CPU if we have done enough accumulation steps.
            elif args.eval_accumulation_steps is not None and (step + 1) % args.eval_accumulation_steps == 0:
                all_losses.to_cpu_and_numpy()
                all_preds.to_cpu_and_numpy()
                all_labels.to_cpu_and_numpy()
                all_inputs.to_cpu_and_numpy()

                del losses, logits, labels, inputs

                torch.cuda.empty_cache()

        # After all calls to `.gather_function`, reset to `gather_for_metrics`:
        self.gather_function = self.accelerator.gather_for_metrics
        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of the evaluation loop
            delattr(self, "_past")

        # Gather all remaining tensors and put them back on the CPU
        all_losses = all_losses.get_arrays()
        all_preds = all_preds.get_arrays()
        all_labels = all_labels.get_arrays()
        all_inputs = all_inputs.get_arrays()

        # Number of samples
        if has_length(eval_dataset):
            num_samples = len(eval_dataset)
        # The instance check is weird and does not actually check for the type, but whether the dataset has the right
        # methods. Therefore we need to make sure it also has the attribute.
        elif isinstance(eval_dataset, IterableDatasetShard) and getattr(eval_dataset, "num_examples", 0) > 0:
            num_samples = eval_dataset.num_examples
        else:
            if has_length(dataloader):
                num_samples = self.num_examples(dataloader)
            else:  # both len(dataloader.dataset) and len(dataloader) fail
                num_samples = observed_num_examples
        if num_samples == 0 and observed_num_examples > 0:
            num_samples = observed_num_examples

        if metrics is None:
            metrics = {}

        # # Compute metrics if a compute_metrics function is provided
        # if self.compute_metrics is not None and all_preds is not None and all_labels is not None:
        #     metrics = self.compute_metrics(
        #         EvalPrediction(predictions=all_preds, label_ids=all_labels)
        #     )

        return EvalLoopOutput(
            predictions=all_preds, 
            label_ids=all_labels, 
            metrics=metrics, 
            num_samples=num_samples
            )

    def _sanitize_generated_image(self, pil_img: Image) -> Image:
        if pil_img is None:
            return None
        unwrapped = self.accelerator.unwrap_model(self.model)
        base_anole = unwrapped.model if _is_peft_model(unwrapped) else unwrapped
        inputs = self.tokenizer(text="<image>", images=pil_img, return_tensors="pt").to(base_anole.device)
        pixel_values = inputs['pixel_values'].to(base_anole.dtype)

        with torch.no_grad():
            img_tokens = base_anole.model.get_image_tokens(pixel_values)
            reconstructed_pixels = base_anole.decode_image_tokens(img_tokens)

        processed_pixels = self.tokenizer.postprocess_pixel_values(reconstructed_pixels)[0]
        np_img = processed_pixels.cpu().numpy().transpose(1, 2, 0)
        return Image.fromarray(np_img.astype(np.uint8))

    def _parse_and_save_image(self, generated_tokens, model, tokenizer, save_path):
        if not isinstance(generated_tokens, torch.Tensor):
            raise TypeError(f"generated_tokens must be a torch.Tensor, but got {type(generated_tokens)}")

        if generated_tokens.dim() == 1:
            tokens_for_split = generated_tokens.unsqueeze(0)
        elif generated_tokens.dim() == 2:
            tokens_for_split = generated_tokens[0].unsqueeze(0) if generated_tokens.shape[0] != 1 else generated_tokens
        else:
            raise ValueError(f"Unsupported shape for generated_tokens: {generated_tokens.shape}. Expected 1D or 2D tensor.")

        base_anole = model.model if _is_peft_model(model) else model
        generated_output = split_token_sequence(
            tokens=tokens_for_split,
            image_seq_length=base_anole.image_token_num,
            boi=base_anole.config.boi_token_id,
            eoi=base_anole.config.eoi_token_id,
            max_length=tokens_for_split.shape[-1],
            pad_token_id=tokenizer.tokenizer.pad_token_id,
        )
        predicted_image_tokens = generated_output['images']

        if predicted_image_tokens and len(predicted_image_tokens) > 0:
            with torch.no_grad():
                decoded_img = base_anole.decode_image_tokens(predicted_image_tokens[0])
            processed_img = tokenizer.postprocess_pixel_values(decoded_img)[0]
            np_img = processed_img.cpu().numpy().transpose(1, 2, 0)
            new_obs_img = Image.fromarray(np_img.astype(np.uint8))
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                new_obs_img.save(save_path)
            return new_obs_img
        print(f"  Generated failed visualization tokens (len={tokens_for_split.shape[-1]})")
        return None

    @staticmethod
    def _extract_action_token_ids_before_boi(tokens_to_decode: List[int], boi_token_id: int) -> List[int]:
        if boi_token_id in tokens_to_decode:
            return tokens_to_decode[:tokens_to_decode.index(boi_token_id)]
        return tokens_to_decode

    def _process_single_trajectory(self, raw_item: Dict, output_dir: str, model: Any,
                                   action_gen_kwargs: Dict, viz_gen_kwargs: Dict,
                                   manager: MemoryBankManager) -> Dict[str, Any]:
        # --- 1. Initialization ---
        unwrapped_model = self.accelerator.unwrap_model(model)
        base_anole = unwrapped_model.model if _is_peft_model(unwrapped_model) else unwrapped_model

        traj_dirname = os.path.basename(os.path.dirname(raw_item['input_img_paths'][0]))
        if self.is_world_process_zero():
            print(f"\n--- Processing Trajectory {traj_dirname} ---")

        manager.setup_for_trajectory(traj_dirname)

        traj_output_dir = os.path.join(output_dir, traj_dirname)
        os.makedirs(traj_output_dir, exist_ok=True)

        start_pose = raw_item['coords'][0]
        current_pose = list(start_pose)  # [x, y, yaw]
        predicted_coords = [list(start_pose)]

        gt_coords_arr = np.array(raw_item['coords'], dtype=np.float64)
        gt_goal_pos = gt_coords_arr[-1, :2] if len(gt_coords_arr) > 1 else None
        if len(gt_coords_arr) > 1:
            step_dists = np.linalg.norm(np.diff(gt_coords_arr[:, :2], axis=0), axis=1)
            traj_mean_step = float(np.mean(step_dists))
        else:
            step_dists = np.array([], dtype=np.float64)
            traj_mean_step = float('nan')

        start_img = raw_item['input_imgs'][0].convert("RGB")
        current_observation = self._sanitize_generated_image(start_img)

        instruction = raw_item.get('instruction', "")
        start_pose_str = f"Starting Point Coordinate: x={start_pose[0]:.3f}, y={start_pose[1]:.3f}, yaw={start_pose[2]:.3f}\n"

        current_trajectory_steps = []
        max_steps = 26
        all_actions = []
        all_decoded = []

        ranges = get_dataset_ranges_by_path(raw_item['input_img_paths'][0])
        dxy_range, dyaw_range = ranges['dxy'], ranges['dyaw']

        # --- 2. Autoregressive Rollout Loop ---
        for step in range(max_steps):
            step_log = {"step": step + 1}
            manager.start_new_step()

            joint_prompt = build_instruction_prompt(
                start_pose_str=start_pose_str,
                dxy_range=dxy_range,
                dyaw_range=dyaw_range,
                instruction_str=instruction,
            )

            joint_inputs = self.tokenizer(
                text=[joint_prompt],
                images=[start_img, current_observation],
                truncation=False,
                return_tensors="pt"
            ).to(base_anole.device)
            if "pixel_values" in joint_inputs:
                joint_inputs["pixel_values"] = joint_inputs["pixel_values"].to(base_anole.dtype)

            joint_gen_kwargs = action_gen_kwargs.copy()
            joint_gen_kwargs["max_new_tokens"] = base_anole.image_token_num + 50
            joint_gen_kwargs = manager.get_action_kwargs(joint_inputs, joint_gen_kwargs, step)

            with torch.amp.autocast(device_type='cuda', dtype=base_anole.dtype):
                joint_outputs = unwrapped_model.generate(**joint_inputs, **joint_gen_kwargs)

            # --- 3. Parse Joint Output (split strictly by BOI token ID, not "<image>") ---
            tokens_to_decode = joint_outputs[0].tolist()
            if tokens_to_decode and isinstance(tokens_to_decode[0], list):
                tokens_to_decode = tokens_to_decode[0]

            action_token_ids = self._extract_action_token_ids_before_boi(
                tokens_to_decode, base_anole.config.boi_token_id
            )
            decoded_action_part = self.tokenizer.decode(
                action_token_ids, skip_special_tokens=False
            ).strip()

            is_stop = "stop" in decoded_action_part.lower()

            pattern = r'(<d[^>]+>)+(<d[^>]+>)'
            cleaned_action_text = re.sub(pattern, r'\2', decoded_action_part)
            all_decoded.append(cleaned_action_text)

            dx, dy, dyaw = 0.0, 0.0, 0.0
            if not is_stop:
                bin_step = self.action_cfg['bin_step']
                dx = extract_bin_values(cleaned_action_text, "dx", bin_step)
                dy = extract_bin_values(cleaned_action_text, "dy", bin_step)
                dyaw = extract_bin_values(cleaned_action_text, "dyaw", bin_step)
                action_string = f"dx: {dx}, dy: {dy}, dyaw: {dyaw}"
            else:
                action_string = "Stop"

            step_log["predicted_action"] = action_string
            if self.is_world_process_zero():
                print(f"  Step {step+1}: Predicted Action: '{action_string}'")

            all_actions.append(action_string)

            current_pose[0] += dx
            current_pose[1] += dy
            current_pose[2] = wrap_angle_rad(current_pose[2] + dyaw)
            predicted_coords.append(list(current_pose))

            save_path = os.path.join(traj_output_dir, f"step_{step+1}_observation.png")
            new_obs_img = self._parse_and_save_image(joint_outputs[0], unwrapped_model, self.tokenizer, save_path)

            step_log["predicted_observation_path"] = save_path if new_obs_img else "GENERATION_FAILED"
            current_trajectory_steps.append(step_log)

            # --- 4. Termination Criteria ---
            should_stop = is_stop or (dx == 0.0 and dy == 0.0 and dyaw == 0.0)
            if should_stop or step == max_steps - 1 or not new_obs_img:
                if self.is_world_process_zero():
                    if should_stop:
                        print("  Stop action predicted or target reached. Ending trajectory.")
                    elif not new_obs_img:
                        logger.warning("  Failed to generate visualization. Ending trajectory.")
                    else:
                        print("  Max steps reached. Ending trajectory.")
                break

            current_observation = self._sanitize_generated_image(new_obs_img)
            manager.store_step_memory()

        # --- 5. Trajectory Metrics (ATE/RPE/SR) ---
        final_position = np.array(current_pose[:2], dtype=np.float64)
        distance_to_goal = float(np.linalg.norm(final_position - gt_goal_pos)) if gt_goal_pos is not None else None
        success_per_traj = (
            float(distance_to_goal < traj_mean_step)
            if (distance_to_goal is not None and not np.isnan(traj_mean_step))
            else float('nan')
        )

        pred_coords_arr = np.array(predicted_coords, dtype=np.float64)
        ate, rpe_trans, rpe_rot = float('nan'), float('nan'), float('nan')

        if len(pred_coords_arr) >= 2:
            try:
                pred_traj_evo = coords_to_evo_traj(pred_coords_arr)
                gt_traj_evo = coords_to_evo_traj(gt_coords_arr)
                ate, rpe_trans, rpe_rot = eval_ate_rpe(gt_traj_evo, pred_traj_evo)
            except Exception as e:
                if self.is_world_process_zero():
                    print(f"Warning: ATE/RPE calculation failed for {traj_dirname} with error: {e}")

        if self.is_world_process_zero():
            print(f"--- Trajectory {traj_dirname} finished. Dist: {distance_to_goal:.3f}, ATE: {ate:.3f}, RPE_trans: {rpe_trans:.3f}, RPE_rot: {rpe_rot:.3f} ---")

        final_eval_record = {
            "trajectory_id": traj_dirname,
            "final_position": final_position.tolist(),
            "goal_position": gt_goal_pos.tolist() if gt_goal_pos is not None else None,
            "distance_to_goal": distance_to_goal,
            "traj_mean_step": traj_mean_step,
            "traj_step_sum": float(np.sum(step_dists)) if len(step_dists) > 0 else 0.0,
            "traj_step_count": int(len(step_dists)),
            "success_per_traj": success_per_traj,
            "ate": ate,
            "rpe_trans": rpe_trans,
            "rpe_rot": rpe_rot,
            "trajectory_actions": all_actions,
            "trajectory_decoded": all_decoded,
        }

        eval_file_path = os.path.join(traj_output_dir, "eval_result.json")
        with open(eval_file_path, "w") as f_eval:
            json.dump(final_eval_record, f_eval, indent=4)

        summary_log = {
            "trajectory_id": traj_dirname,
            "input_start_img_path": raw_item['input_img_paths'][0],
            "input_goal_img_path": raw_item['input_img_paths'][1],
            "ground_truth_goal_path": raw_item['label_img_paths'][0],
            "steps": current_trajectory_steps,
            **final_eval_record,
        }

        return {**final_eval_record, "summary_log": summary_log}

    @staticmethod
    def _shard_indices(total_len: int, rank: int, world_size: int) -> List[int]:
        return list(range(rank, total_len, world_size))

    @staticmethod
    def _scan_cached_trajectories(test_examples: Dataset, output_dir: str):
        """Scan output_dir for completed per-trajectory eval_result.json files for lossless resume."""
        if hasattr(test_examples, "column_names") and "input_img_paths" in test_examples.column_names:
            input_paths_col = test_examples["input_img_paths"]
            label_paths_col = (
                test_examples["label_img_paths"]
                if "label_img_paths" in test_examples.column_names
                else [[""] for _ in range(len(input_paths_col))]
            )
        else:
            input_paths_col = [ex["input_img_paths"] for ex in test_examples]
            label_paths_col = [ex.get("label_img_paths", [""]) for ex in test_examples]

        traj_dirnames = []
        cached_logs_by_id = {}
        pending_indices = []

        for idx, (in_paths, lbl_paths) in enumerate(zip(input_paths_col, label_paths_col)):
            traj_dirname = os.path.basename(os.path.dirname(in_paths[0]))
            traj_dirnames.append(traj_dirname)
            traj_output_dir = os.path.join(output_dir, traj_dirname)
            eval_file_path = os.path.join(traj_output_dir, "eval_result.json")
            cached = None
            if os.path.isfile(eval_file_path):
                try:
                    with open(eval_file_path, "r", encoding="utf-8") as f_eval:
                        data = json.load(f_eval)
                    if (
                        isinstance(data, dict)
                        and data.get("trajectory_id") == traj_dirname
                        and isinstance(data.get("trajectory_actions"), list)
                    ):
                        cached = data
                except Exception:
                    cached = None

            if cached is not None:
                steps = []
                for step_num, act_str in enumerate(cached["trajectory_actions"], start=1):
                    save_path = os.path.join(traj_output_dir, f"step_{step_num}_observation.png")
                    steps.append({
                        "step": step_num,
                        "predicted_action": act_str,
                        "predicted_observation_path": save_path if os.path.isfile(save_path) else "GENERATION_FAILED",
                    })
                cached_logs_by_id[traj_dirname] = {
                    "trajectory_id": traj_dirname,
                    "input_start_img_path": in_paths[0],
                    "input_goal_img_path": in_paths[1] if len(in_paths) > 1 else in_paths[0],
                    "ground_truth_goal_path": lbl_paths[0] if lbl_paths else "",
                    "steps": steps,
                    **cached,
                }
            else:
                pending_indices.append(idx)

        return traj_dirnames, cached_logs_by_id, pending_indices

    def task_level_evaluation_loop(self, test_dataset: Dataset, test_examples: Dataset, metric_key_prefix: str = "eval") -> Dict[str, float]:
        logger.info("\n***** Running Task-Level Trajectory Generation *****")

        model = self._wrap_model(self.model, training=False)
        model.eval()

        manager = MemoryBankManager(
            model=model,
            trainer=self,
            use_memory_bank_inference=self.args.use_memory_bank_inference,
        )
        if manager.is_enabled and hasattr(model, 'enable_memory_bank'):
            try:
                model.enable_memory_bank()
            except Exception as e:
                if self.is_world_process_zero():
                    print(f"  Warning: Failed to enable memory bank: {e}")

        output_dir = os.path.join(self.args.output_dir, f"{metric_key_prefix}_task_level_results")
        os.makedirs(output_dir, exist_ok=True)
        if self.is_world_process_zero():
            print(f"  Saving task-level results to: {output_dir}")

        viz_generation_kwargs = {
            "num_beams": 1,
            "max_new_tokens": (self.accelerator.unwrap_model(model).model.image_token_num if _is_peft_model(self.accelerator.unwrap_model(model)) else self.accelerator.unwrap_model(model).image_token_num) + 20,
            "temperature": 0.7,
            "top_p": 0.9,
        }
        action_generation_kwargs = self._gen_kwargs if hasattr(self, '_gen_kwargs') else {}

        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        traj_dirnames, cached_logs_by_id, pending_indices = self._scan_cached_trajectories(
            test_examples, output_dir
        )
        pending_shard_positions = self._shard_indices(len(pending_indices), rank, world_size)
        shard_indices = [pending_indices[p] for p in pending_shard_positions]
        print(
            f"[Rank {rank}/{world_size}] Resume scan: {len(cached_logs_by_id)} cached, "
            f"processing {len(shard_indices)} / {len(pending_indices)} remaining trajectories "
            f"(total={len(test_examples)})."
        )

        shard_logs = []
        for pos_idx, item_idx in enumerate(shard_indices):
            raw_item = test_examples[item_idx]
            result = self._process_single_trajectory(
                raw_item,
                output_dir,
                model,
                action_generation_kwargs,
                viz_generation_kwargs,
                manager,
            )
            shard_logs.append(result["summary_log"])
            if self.is_world_process_zero() and (pos_idx + 1) % 20 == 0:
                print(f"[Rank 0 progress] {pos_idx + 1}/{len(shard_indices)} shard trajectories completed.")

        rank_log_path = os.path.join(output_dir, f"predictions_log_rank{rank}.json")
        with open(rank_log_path, "w", encoding="utf-8") as f:
            json.dump(shard_logs, f, indent=2, ensure_ascii=False)

        if dist.is_initialized():
            dist.barrier()

        merged_by_id = dict(cached_logs_by_id)
        for r in range(world_size):
            r_path = os.path.join(output_dir, f"predictions_log_rank{r}.json")
            if os.path.isfile(r_path):
                with open(r_path, "r", encoding="utf-8") as f:
                    for rec in json.load(f):
                        tid = rec.get("trajectory_id")
                        if tid:
                            merged_by_id[tid] = rec
        all_trajectories_log = [merged_by_id[tid] for tid in traj_dirnames if tid in merged_by_id]

        distances = [rec["distance_to_goal"] for rec in all_trajectories_log if rec.get("distance_to_goal") is not None]
        ates = [rec.get("ate", float('nan')) for rec in all_trajectories_log]
        rpe_trans = [rec.get("rpe_trans", float('nan')) for rec in all_trajectories_log]
        rpe_rots = [rec.get("rpe_rot", float('nan')) for rec in all_trajectories_log]
        sr_per_traj_list = [rec.get("success_per_traj", float('nan')) for rec in all_trajectories_log]

        total_step_sum = sum(rec.get("traj_step_sum", 0.0) for rec in all_trajectories_log)
        total_step_count = sum(rec.get("traj_step_count", 0) for rec in all_trajectories_log)
        global_mean_step = (total_step_sum / total_step_count) if total_step_count > 0 else float('nan')
        sr_global = (
            float(np.mean([float(d < global_mean_step) for d in distances]))
            if (distances and not np.isnan(global_mean_step))
            else float('nan')
        )

        if self.is_world_process_zero():
            log_file_path = os.path.join(output_dir, "predictions_log_by_name.json")
            with open(log_file_path, "w", encoding="utf-8") as f:
                json.dump(all_trajectories_log, f, indent=2, ensure_ascii=False)
            print(f"\nFull merged trajectory log ({len(all_trajectories_log)} trajs) saved to: {log_file_path}")

        metrics = {
            f"{metric_key_prefix}_mean_distance": float(np.nanmean(distances)) if distances else float('nan'),
            f"{metric_key_prefix}_mean_ate": float(np.nanmean(ates)) if ates else float('nan'),
            f"{metric_key_prefix}_mean_rpe": float(np.nanmean(rpe_trans)) if rpe_trans else float('nan'),
            f"{metric_key_prefix}_mean_rpe_rot": float(np.nanmean(rpe_rots)) if rpe_rots else float('nan'),
            f"{metric_key_prefix}_sr_global": sr_global,
            f"{metric_key_prefix}_sr_per_traj": float(np.nanmean(sr_per_traj_list)) if sr_per_traj_list else float('nan'),
            f"{metric_key_prefix}_global_mean_step": global_mean_step,
            f"{metric_key_prefix}_samples_processed": len(all_trajectories_log),
        }
        self.log(metrics)
        return metrics

    def _stitch_and_save_comparison_image(self, gt_img: Image.Image, pred_img: Image.Image, save_path: str):
        gt_img = gt_img.resize((256, 256))
        pred_img = pred_img.resize((256, 256))
        
        comparison_img = Image.new('RGB', (256 * 2, 256))
        comparison_img.paste(gt_img, (0, 0))
        comparison_img.paste(pred_img, (256, 0))
        comparison_img.save(save_path)
