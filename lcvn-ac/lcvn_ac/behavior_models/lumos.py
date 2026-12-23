try:
    import flash_attn.flash_attn_interface as _fa

    for _old, _new in [
        ("_wrapped_flash_attn_forward", "_flash_attn_forward"),
        ("_wrapped_flash_attn_backward", "_flash_attn_backward"),
    ]:
        if not hasattr(_fa, _old) and hasattr(_fa, _new):
            setattr(_fa, _old, getattr(_fa, _new))
except ImportError:
    pass

import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from pytorch_lightning.utilities import rank_zero_only
from torch import Tensor
from torch.nn.functional import cross_entropy

from lcvn_ac.behavior_models.decoders.action_decoder import ActionDecoder
from lcvn_ac.behavior_models.decoders.stop_head import StopHead
from lcvn_ac.utils.distributions import State
from lcvn_ac.utils.rl_utils import action_mse, lambda_return, max_cos
from lcvn_ac.utils.trajectory_logger import TrajectoryLogger, disable_trajectory_logging

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = logging.getLogger(__name__)

try:
    _silent = str(os.environ.get("LCVN_AC_SILENT", "1")).lower() in ("1", "true", "yes")
    if _silent:
        logger.setLevel(logging.ERROR)
except Exception:
    pass

torch.set_float32_matmul_precision("high")

import torch._dynamo

torch._dynamo.config.suppress_errors = True


@rank_zero_only
def log_rank_0(*args, **kwargs):
    logger.info(*args, **kwargs)


def _resolve_cfg_arg(val: Any) -> Any:
    """Resolve cross-section Hydra interpolations into a detached config/container."""
    if isinstance(val, DictConfig):
        return OmegaConf.create(OmegaConf.to_container(val, resolve=True))
    if isinstance(val, ListConfig):
        return OmegaConf.to_container(val, resolve=True)
    return val


def _resolve_hp_tree(obj: Any) -> Any:
    """Recursively convert DictConfig/ListConfig entries in hyper_parameters to resolved primitives."""
    if isinstance(obj, (DictConfig, ListConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, dict):
        return {k: _resolve_hp_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_hp_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_hp_tree(v) for v in obj)
    return obj


def _integrate_ego_geom_batch(
    actions_seq: Tensor,
    init_geom: Optional[Tensor] = None,
) -> Tensor:
    """
    Integrate ego actions (T, B, 4) into 5D scale-invariant SE(2) geometry (T, B, 5)
    for Stage 3B no_grad StopHead monitoring (exact when ep_step[0] == 0).
    """
    t_len, b_sz = actions_seq.shape[:2]
    device = actions_seq.device
    geom_out = torch.zeros((t_len, b_sz, 5), device=device, dtype=torch.float32)
    if init_geom is not None:
        geom_out[0] = init_geom.float()

    net_x = torch.zeros(b_sz, device=device, dtype=torch.float32)
    net_y = torch.zeros(b_sz, device=device, dtype=torch.float32)
    net_yaw = torch.zeros(b_sz, device=device, dtype=torch.float32)
    cum_len = torch.zeros(b_sz, device=device, dtype=torch.float32)
    cum_abs_yaw = torch.zeros(b_sz, device=device, dtype=torch.float32)

    for k in range(t_len - 1):
        dx_e = actions_seq[k, :, 0].float()
        dy_e = actions_seq[k, :, 1].float()
        dyaw = actions_seq[k, :, 2].float()
        c = torch.cos(net_yaw)
        s = torch.sin(net_yaw)
        net_x = net_x + c * dx_e - s * dy_e
        net_y = net_y + s * dx_e + c * dy_e
        net_yaw = net_yaw + dyaw
        cum_len = cum_len + torch.hypot(dx_e, dy_e)
        cum_abs_yaw = cum_abs_yaw + dyaw.abs()
        denom = cum_len + 1e-3
        geom_out[k + 1, :, 0] = torch.sin(net_yaw)
        geom_out[k + 1, :, 1] = torch.cos(net_yaw) - 1.0
        geom_out[k + 1, :, 2] = net_x / denom
        geom_out[k + 1, :, 3] = net_y / denom
        geom_out[k + 1, :, 4] = torch.clamp(cum_abs_yaw / math.pi, 0.0, 2.0)
    return geom_out


class LUMOS(pl.LightningModule):
    def __init__(
        self,
        perceptual_encoder: DictConfig,
        plan_proposal: Optional[DictConfig],
        plan_recognition: Optional[DictConfig],
        language_goal: DictConfig,
        action_decoder: DictConfig,
        critic: DictConfig,
        distribution: Optional[DictConfig],
        loss: DictConfig,
        actor_optimizer: DictConfig,
        critic_optimizer: DictConfig,
        seq_len: int,
        name: str,
        use_clip_auxiliary_loss: bool = False,
        use_bc_loss: bool = True,
        stop_head: Optional[DictConfig] = None,
        stop_optimizer: Optional[DictConfig] = None,
        use_plan: bool = True,
        kl_warmup_epochs: int = 5,
        kl_free_bits: float = 0.05,
        prior_anchor_beta: float = 1e-3,
        temperature: float = 1.0,
        replan_freq: int = 30,
        proj_vis_lang: Optional[DictConfig] = None,
        lcvn_worldmodel: Optional[DictConfig] = None,
        nwm_diffusion_steps: int = 6,
        predict_diffusion_steps: int = 10,
        dfot_checkpoint_path: Optional[str] = None,
        dfot_vae_checkpoint_path: Optional[str] = None,
        dfot_config_path: Optional[str] = None,
        dfot_warm_start_mode: str = "none",
        gt_rollout_epochs: int = 0,
        use_encoded_obs_for_ac: bool = False,
        action_frame: str = "ego",
        use_anti_hack_reward: bool = False,
    ) -> None:
        super(LUMOS, self).__init__()
        self.name = name
        self.seq_len = int(seq_len)
        self.use_encoded_obs_for_ac = bool(use_encoded_obs_for_ac)
        self.use_plan = bool(use_plan)
        self.action_frame = str(action_frame)
        if self.action_frame not in ("world", "ego"):
            raise ValueError(f"Unsupported action_frame: {self.action_frame}")
        self.dfot_warm_start_mode = str(dfot_warm_start_mode)
        if self.dfot_warm_start_mode not in ("none", "causal"):
            raise ValueError(
                f"Unsupported dfot_warm_start_mode={self.dfot_warm_start_mode!r}; expected 'none' or 'causal'."
            )
        self.use_anti_hack_reward = bool(use_anti_hack_reward)

        # Resolve all Hydra DictConfig/ListConfig args while parent root is still attached
        # so cross-section interpolations (${datamodule.*}, ${behavior_model.*}) are
        # materialized before setup_input_sizes and save_hyperparameters().
        perceptual_encoder = _resolve_cfg_arg(perceptual_encoder)
        plan_proposal = _resolve_cfg_arg(plan_proposal)
        plan_recognition = _resolve_cfg_arg(plan_recognition)
        language_goal = _resolve_cfg_arg(language_goal)
        action_decoder = _resolve_cfg_arg(action_decoder)
        critic = _resolve_cfg_arg(critic)
        distribution = _resolve_cfg_arg(distribution)
        loss = _resolve_cfg_arg(loss)
        actor_optimizer = _resolve_cfg_arg(actor_optimizer)
        critic_optimizer = _resolve_cfg_arg(critic_optimizer)
        stop_head = _resolve_cfg_arg(stop_head)
        stop_optimizer = _resolve_cfg_arg(stop_optimizer)
        proj_vis_lang = _resolve_cfg_arg(proj_vis_lang)
        lcvn_worldmodel = _resolve_cfg_arg(lcvn_worldmodel)

        self.lwm_cfg = lcvn_worldmodel
        self.lwm_enabled = bool(lcvn_worldmodel) and bool(getattr(lcvn_worldmodel, "enabled", False))
        self.nwm_diffusion_steps = int(nwm_diffusion_steps)
        self.predict_diffusion_steps = int(predict_diffusion_steps)
        self.vae_latent_dim = 4096
        self.vae_latent_shape_chw = (4, 32, 32)

        self.setup_input_sizes(
            perceptual_encoder=perceptual_encoder,
            plan_proposal=plan_proposal,
            plan_recognition=plan_recognition,
            language_goal=language_goal,
            action_decoder=action_decoder,
            critic=critic,
            distribution=distribution,
            proj_vis_lang=proj_vis_lang,
            use_encoded_obs_for_ac=self.use_encoded_obs_for_ac,
            use_plan=self.use_plan,
        )

        with open_dict(perceptual_encoder):
            if getattr(perceptual_encoder, "latent_dim_flat", None) is None:
                perceptual_encoder.latent_dim_flat = 4096

        if stop_head is not None:
            with open_dict(stop_head):
                if getattr(stop_head, "lang_dim", None) is None:
                    stop_head.lang_dim = int(getattr(language_goal, "in_features", 768))

        self.perceptual_encoder = hydra.utils.instantiate(perceptual_encoder)

        if self.use_plan:
            assert distribution is not None and plan_proposal is not None and plan_recognition is not None
            self.dist = hydra.utils.instantiate(distribution)
            self.plan_proposal = hydra.utils.instantiate(plan_proposal, dist=self.dist)
            self.plan_recognition = hydra.utils.instantiate(plan_recognition, dist=self.dist)
        else:
            self.dist = None
            self.plan_proposal = None
            self.plan_recognition = None

        self.language_goal = hydra.utils.instantiate(language_goal)
        self.action_decoder: ActionDecoder = hydra.utils.instantiate(action_decoder)
        self.critic = hydra.utils.instantiate(critic)

        if stop_head is not None:
            self.stop_head: StopHead = hydra.utils.instantiate(stop_head)
        else:
            self.stop_head = StopHead(lang_dim=int(getattr(language_goal, "in_features", 768)))

        self.lambda_gae = float(loss.lambda_gae)
        self.gamma = float(loss.gamma)
        self.rho = float(loss.rho)
        self.eta = float(loss.eta)
        self.eps = torch.finfo(torch.float32).eps
        self.grad_clip = float(loss.grad_clip)
        self.target_update_interval = int(loss.target_update_interval)
        self.clip_auxiliary_loss_beta = float(loss.clip_auxiliary_loss_beta)
        self.kl_beta = float(loss.kl_beta)
        self.kl_balancing_mix = float(loss.kl_balancing_mix)
        self.kl_warmup_epochs = int(kl_warmup_epochs)
        self.kl_free_bits = float(kl_free_bits)
        self.prior_anchor_beta = float(prior_anchor_beta)
        self.temperature = float(temperature)
        self.bc_alpha = float(loss.bc_alpha)
        self.actor_alpha = float(loss.actor_alpha)
        self.gt_rollout_epochs = int(gt_rollout_epochs)

        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.stop_optimizer_cfg = stop_optimizer
        self.automatic_optimization = False

        self.use_clip_auxiliary_loss = bool(use_clip_auxiliary_loss)
        if self.use_clip_auxiliary_loss:
            assert proj_vis_lang is not None
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
            self.proj_vis_lang = hydra.utils.instantiate(proj_vis_lang)

        self.use_bc_loss = bool(use_bc_loss)
        self.replan_freq = int(replan_freq)
        self.save_hyperparameters()

        self.dfot_checkpoint_path = dfot_checkpoint_path or (
            getattr(self.lwm_cfg, "dfot_checkpoint_path", None) if self.lwm_cfg is not None else None
        )
        self.dfot_vae_checkpoint_path = dfot_vae_checkpoint_path or (
            getattr(self.lwm_cfg, "dfot_vae_checkpoint_path", None) if self.lwm_cfg is not None else None
        )
        self.dfot_config_path = dfot_config_path or (
            getattr(self.lwm_cfg, "dfot_config_path", None) if self.lwm_cfg is not None else None
        )
        self._last_rollout_metrics: Dict[str, float] = {}
        self.dfot_inferencer = None
        self._dfot_history_initialized = False
        self._dfot_history_latents = None
        self._dfot_history_actions = None
        self._dfot_init_pending = bool(self.lwm_enabled)

        # Plain non-Module dict so fallback CLIP is excluded from state_dict & optimizers
        self._fallback_clip_cache: Dict[str, Any] = {}
        self.trajectory_counter = 0

        try:
            disable_trajectory_logging()
        except Exception:
            pass

    @staticmethod
    def setup_input_sizes(
        perceptual_encoder: Optional[DictConfig] = None,
        plan_proposal: Optional[DictConfig] = None,
        plan_recognition: Optional[DictConfig] = None,
        language_goal: Optional[DictConfig] = None,
        action_decoder: Optional[DictConfig] = None,
        critic: Optional[DictConfig] = None,
        distribution: Optional[DictConfig] = None,
        proj_vis_lang: Optional[DictConfig] = None,
        use_encoded_obs_for_ac: bool = False,
        use_plan: bool = True,
    ) -> None:
        """Propagate feature dimensions across all AC submodules."""
        latent_size = 4096
        perc_dim = int(getattr(perceptual_encoder, "visual_features", 128)) if perceptual_encoder is not None else 128
        latent_goal_dim = int(getattr(language_goal, "latent_goal_features", 128)) if language_goal is not None else 128
        ac_obs_dim = perc_dim if use_encoded_obs_for_ac else latent_size

        if use_plan and distribution is not None:
            if distribution.dist == "discrete":
                plan_dim = int(distribution.class_size) * int(distribution.category_size)
            elif distribution.dist == "continuous":
                plan_dim = int(distribution.plan_features)
            else:
                raise ValueError(f"Unsupported distribution type: {distribution.dist}")
        else:
            plan_dim = 0

        if use_plan and plan_proposal is not None:
            with open_dict(plan_proposal):
                plan_proposal.perceptual_features = perc_dim
                plan_proposal.latent_goal_features = latent_goal_dim
                plan_proposal.plan_features = plan_dim

        if use_plan and plan_recognition is not None:
            with open_dict(plan_recognition):
                plan_recognition.in_features = perc_dim
                plan_recognition.latent_goal_features = latent_goal_dim
                plan_recognition.plan_features = plan_dim

        if action_decoder is not None:
            with open_dict(action_decoder):
                action_decoder.perceptual_features = ac_obs_dim
                action_decoder.latent_goal_features = latent_goal_dim
                action_decoder.plan_features = plan_dim

        if critic is not None:
            with open_dict(critic):
                critic.perceptual_features = ac_obs_dim
                critic.latent_goal_features = latent_goal_dim
                critic.plan_features = plan_dim

        if proj_vis_lang is not None:
            with open_dict(proj_vis_lang):
                proj_vis_lang.lang_dim = latent_goal_dim
                proj_vis_lang.im_dim = (
                    int(getattr(plan_recognition, "fc_hidden_size", 256))
                    if (use_plan and plan_recognition is not None)
                    else perc_dim
                )

    def configure_optimizers(self):
        self.actor_params = (
            list(self.action_decoder.parameters())
            + list(self.perceptual_encoder.parameters())
            + list(self.language_goal.parameters())
        )
        if self.use_plan:
            self.actor_params += list(self.plan_proposal.parameters()) + list(
                self.plan_recognition.parameters()
            )
        if self.use_clip_auxiliary_loss:
            self.actor_params += list(self.proj_vis_lang.parameters()) + [self.logit_scale]

        actor_optimizer = hydra.utils.instantiate(self.actor_optimizer, params=self.actor_params)
        critic_optimizer = hydra.utils.instantiate(self.critic_optimizer, params=self.critic.parameters())
        if self.stop_optimizer_cfg is not None:
            stop_optimizer = hydra.utils.instantiate(
                self.stop_optimizer_cfg, params=self.stop_head.parameters()
            )
        else:
            stop_optimizer = torch.optim.AdamW(self.stop_head.parameters(), lr=2e-4, weight_decay=0.05)

        return [actor_optimizer, critic_optimizer, stop_optimizer]

    @torch.no_grad()
    def encode_raw_instructions(self, raw_instructions: Sequence[Optional[str]]) -> Tensor:
        """
        Encode raw instruction strings into 768D CLIP-L/14 pooler_output embeddings.
        Reuses dfot_inferencer.model.clip_encoder when loaded; otherwise uses a lazy
        fallback excluded from checkpoint state_dict and optimizers.
        """
        texts = [s if isinstance(s, str) else "" for s in raw_instructions]
        if (
            self.dfot_inferencer is not None
            and getattr(self.dfot_inferencer, "model", None) is not None
            and hasattr(self.dfot_inferencer.model, "clip_encoder")
            and hasattr(self.dfot_inferencer.model, "tokenizer")
        ):
            tokenizer = self.dfot_inferencer.model.tokenizer
            clip_encoder = self.dfot_inferencer.model.clip_encoder
        else:
            if "model" not in self._fallback_clip_cache:
                from transformers import CLIPTextModel, CLIPTokenizer

                model_id = "openai/clip-vit-large-patch14"
                tokenizer = CLIPTokenizer.from_pretrained(model_id)
                clip_encoder = CLIPTextModel.from_pretrained(model_id, use_safetensors=True)
                clip_encoder.eval()
                for p in clip_encoder.parameters():
                    p.requires_grad_(False)
                self._fallback_clip_cache["tokenizer"] = tokenizer
                self._fallback_clip_cache["model"] = clip_encoder
            tokenizer = self._fallback_clip_cache["tokenizer"]
            clip_encoder = self._fallback_clip_cache["model"].to(self.device)

        clip_encoder.eval()
        tokens = tokenizer(
            texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        return clip_encoder(**tokens).pooler_output.float()

    def _ensure_dfot_inferencer(self) -> None:
        if self.lwm_enabled and self.dfot_inferencer is None:
            device_str = (
                f"cuda:{self.device.index}"
                if self.device.type == "cuda" and getattr(self.device, "index", None) is not None
                else ("cuda" if self.device.type == "cuda" else "cpu")
            )
            log_rank_0(f"Initializing DFoT inferencer on {device_str}...")
            from lcvn_ac.utils.pure_infer import create_inferencer

            self.dfot_inferencer = create_inferencer(
                dfot_checkpoint_path=self.dfot_checkpoint_path,
                vae_checkpoint_path=self.dfot_vae_checkpoint_path,
                device=device_str,
                denoise_steps=int(self.predict_diffusion_steps),
                dfot_config_path=self.dfot_config_path,
            )
            log_rank_0("DFoT pure inference initialized.")

    def _reset_dfot_history(self) -> None:
        self._dfot_history_initialized = False
        self._dfot_history_latents = None
        self._dfot_history_actions = None

    @torch.no_grad()
    def _predict_next_state_with_dfot(
        self,
        current_vae_latent: Tensor,
        action_batch: Tensor,
        raw_instructions_batch: Optional[List[str]] = None,
        i_clip=None,
    ) -> Tensor:
        assert self.lwm_enabled and self.dfot_inferencer is not None, (
            "Lcvn WorldModel is enabled but inferencer is not available"
        )
        B = current_vae_latent.shape[0]
        dfot_action = torch.zeros((B, 4), device=current_vae_latent.device, dtype=torch.float32)
        dfot_action[:, :3] = action_batch[:, :3]
        dfot_action[:, 3] = 0.1

        if (not self._dfot_history_initialized) or (self._dfot_history_latents.shape[0] != B):
            assert current_vae_latent.shape[-2:] == (32, 32), (
                f"current_vae_latent must be 32x32, got {current_vae_latent.shape}"
            )
            self._dfot_history_latents = current_vae_latent.unsqueeze(1).repeat(1, 4, 1, 1, 1)
            self._dfot_history_actions = torch.zeros(
                (B, 4, 4), device=current_vae_latent.device, dtype=torch.float32
            )
            self._dfot_history_actions[:, :3, 3] = 0.1
            self._dfot_history_actions[:, 3] = dfot_action
            self._dfot_history_initialized = True
        else:
            self._dfot_history_latents = torch.cat(
                [self._dfot_history_latents[:, 1:], current_vae_latent.unsqueeze(1)], dim=1
            )
            self._dfot_history_actions = torch.cat(
                [self._dfot_history_actions[:, 1:], dfot_action.unsqueeze(1)], dim=1
            )

        pred_latent_32, _ = self.dfot_inferencer.predict(
            self._dfot_history_latents,
            self._dfot_history_actions,
            return_rgb=False,
            instructions=raw_instructions_batch,
            i_clip=i_clip,
        )
        return pred_latent_32

    def nwm_step(
        self,
        current_vae_latent: Tensor,
        action_batch: Tensor,
        raw_instructions_batch: Optional[List[str]] = None,
        i_clip=None,
    ) -> Tensor:
        if self.lwm_enabled:
            if self.dfot_inferencer is None:
                self._ensure_dfot_inferencer()
            return self._predict_next_state_with_dfot(
                current_vae_latent, action_batch, raw_instructions_batch, i_clip=i_clip
            )
        return torch.zeros_like(current_vae_latent)

    def _compute_step_reward(
        self,
        pred_state: Tensor,
        prev_state: Tensor,
        gt_next_state: Tensor,
        a_hat: Tensor,
        gt_act: Optional[Tensor],
    ) -> Tensor:
        pred_flat = pred_state.flatten(start_dim=1)
        gt_flat = gt_next_state.flatten(start_dim=1)
        if self.use_anti_hack_reward and gt_act is not None:
            prev_flat = prev_state.flatten(start_dim=1)
            r_vis_prog = max_cos(pred_flat, gt_flat) - max_cos(prev_flat, gt_flat)
            act_err_sq = ((a_hat[:, :3].detach() - gt_act[:, :3]) ** 2).sum(dim=-1)
            r_act = torch.exp(-act_err_sq / 0.1)
            return r_act + r_vis_prog
        return max_cos(pred_flat, gt_flat)

    def _rollout_wm_imagination(
        self,
        vae_latent: Tensor,
        latent_goal: Tensor,
        sampled_plan: Optional[Tensor],
        raw_instructions_batch: Optional[List[str]],
        gt_acts: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, List[Tensor], List[Tensor], Tensor]:
        """Pure ego-frame rollout through frozen WM (no yaw_0 or ego->world rotation)."""
        t_len, b_sz = vae_latent.shape[:2]
        device = vae_latent.device

        cached_i_clip = None
        if self.lwm_enabled:
            self._ensure_dfot_inferencer()
            if self.dfot_inferencer is not None and hasattr(self.dfot_inferencer, "encode_instructions"):
                cached_i_clip = self.dfot_inferencer.encode_instructions(raw_instructions_batch, b_sz)

        state_cur = vae_latent[0]
        val_buffer: List[Tensor] = []
        target_buffer: List[Tensor] = []
        rewards: List[Tensor] = []
        actions: List[Tensor] = []
        entropy_buf: List[Tensor] = []
        log_probs_buf: List[Tensor] = []
        means_buf: List[Tensor] = []
        log_stds_buf: List[Tensor] = []
        wm_states_seq: List[Tensor] = []

        for k in range(t_len):
            wm_states_seq.append(state_cur)
            flat_state = torch.flatten(state_cur, start_dim=1)
            current_feature = self.perceptual_encoder(flat_state) if self.use_encoded_obs_for_ac else flat_state
            log_stds, means = self.action_decoder(current_feature, latent_goal, sampled_plan)
            if deterministic:
                a_hat = torch.tanh(means) * self.action_decoder.scale
                ent = torch.zeros_like(means)
                log_prob = torch.zeros(b_sz, device=device, dtype=torch.float32)
            else:
                a_hat, ent, log_prob = self.action_decoder._sample(log_stds, means)

            v_hat, v_t = self.get_value(
                current_feature.detach(),
                latent_goal.detach(),
                sampled_plan.detach() if sampled_plan is not None else None,
            )

            wm_actions = torch.zeros((b_sz, 4), device=device, dtype=torch.float32)
            wm_actions[:, :3] = a_hat[:, :3].detach()
            wm_actions[:, 3] = 0.1

            if k < t_len - 1:
                prev_state = state_cur
                if self.dfot_warm_start_mode == "causal" and t_len >= 4 and k < 3:
                    self._ensure_dfot_inferencer()
                    if (not self._dfot_history_initialized) or (self._dfot_history_latents.shape[0] != b_sz):
                        self._dfot_history_latents = state_cur.unsqueeze(1).repeat(1, 4, 1, 1, 1)
                        self._dfot_history_actions = torch.zeros((b_sz, 4, 4), device=device, dtype=torch.float32)
                        self._dfot_history_actions[:, :3, 3] = 0.1
                        self._dfot_history_actions[:, 3] = wm_actions
                        self._dfot_history_initialized = True
                    else:
                        self._dfot_history_latents = torch.cat(
                            [self._dfot_history_latents[:, 1:], state_cur.unsqueeze(1)], dim=1
                        )
                        self._dfot_history_actions = torch.cat(
                            [self._dfot_history_actions[:, 1:], wm_actions.unsqueeze(1)], dim=1
                        )
                    state_cur = vae_latent[k + 1]
                else:
                    state_cur = self.nwm_step(state_cur, wm_actions, raw_instructions_batch, i_clip=cached_i_clip)

                gt_act_k = gt_acts[k] if gt_acts is not None else None
                reward = self._compute_step_reward(state_cur, prev_state, vae_latent[k + 1], a_hat, gt_act_k)
            else:
                reward = torch.zeros(b_sz, device=device, dtype=torch.float32)

            actions.append(a_hat)
            log_probs_buf.append(log_prob)
            means_buf.append(means)
            log_stds_buf.append(log_stds)
            entropy_buf.append(ent)
            val_buffer.append(v_hat.squeeze(-1))
            target_buffer.append(v_t.squeeze(-1))
            rewards.append(reward)

        return (
            torch.stack(actions),
            torch.stack(log_probs_buf),
            torch.stack(means_buf),
            torch.stack(log_stds_buf),
            torch.stack(entropy_buf),
            torch.stack(val_buffer),
            target_buffer,
            rewards,
            torch.stack(wm_states_seq),
        )

    def forward_train(
        self,
        codes: Tensor,
        latent_goal: Tensor,
        gt_acts: Tensor,
        vae_latent: Tensor,
        raw_instructions: Optional[List[str]] = None,
        use_gt_rollout: bool = False,
        valid_mask: Optional[Tensor] = None,
        is_terminal: Optional[Tensor] = None,
        ep_step: Optional[Tensor] = None,
        ep_len: Optional[Tensor] = None,
        geom_feats: Optional[Tensor] = None,
        lang_emb: Optional[Tensor] = None,
        ep_start_vae_latent: Optional[Tensor] = None,
        ep_terminal_vae_latent: Optional[Tensor] = None,
        ep_terminal_geom: Optional[Tensor] = None,
        gt_discrete_acts: Optional[Tensor] = None,
        robot_obs: Optional[Tensor] = None,
    ):
        t_len, b_sz = vae_latent.shape[:2]
        device = vae_latent.device

        if valid_mask is None:
            valid_mask = torch.ones((t_len, b_sz), device=device, dtype=torch.bool)
        if is_terminal is None:
            is_terminal = torch.zeros((t_len, b_sz), device=device, dtype=torch.bool)
            is_terminal[-1] = True
        if ep_step is None:
            ep_step = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(1).expand(t_len, b_sz)
        if ep_len is None:
            ep_len = torch.full((b_sz,), t_len, device=device, dtype=torch.long)
        if geom_feats is None:
            geom_feats = torch.zeros((t_len, b_sz, 5), device=device, dtype=torch.float32)
        if ep_start_vae_latent is None:
            ep_start_vae_latent = vae_latent[0]
        if ep_terminal_vae_latent is None:
            ep_terminal_vae_latent = vae_latent[-1]
        if ep_terminal_geom is None:
            ep_terminal_geom = geom_feats[-1]
        if lang_emb is None:
            if raw_instructions is not None:
                lang_emb = self.encode_raw_instructions(raw_instructions)
            else:
                lang_emb = torch.zeros((b_sz, self.stop_head.lang_dim), device=device, dtype=torch.float32)

        # ------------ Branch 1: GT vectorized BC + Plan KL + StopHead (Always runs) ------------ #
        if self.use_plan:
            pp_state = self.plan_proposal(codes[0], latent_goal)
            pp_dist = self.dist.get_dist(pp_state)
            pr_state, seq_feat = self.plan_recognition(
                codes, gt_acts, latent_goal, valid_mask=valid_mask
            )
            pr_dist = self.dist.get_dist(pr_state)
            z_expert = pr_dist.rsample()
            if self.dist.dist == "discrete":
                z_expert = torch.flatten(z_expert, start_dim=-2, end_dim=-1)
        else:
            pp_state = None
            pr_state = None
            pp_dist = None
            z_expert = None
            seq_feat = codes.mean(dim=0)

        bc_obs = codes if self.use_encoded_obs_for_ac else torch.flatten(vae_latent, start_dim=2)
        latent_goal_t = latent_goal.unsqueeze(0).expand(t_len, b_sz, -1)
        z_expert_t = z_expert.unsqueeze(0).expand(t_len, b_sz, -1) if z_expert is not None else None
        bc_log_stds, bc_means = self.action_decoder(bc_obs, latent_goal_t, z_expert_t)
        bc_actions = torch.tanh(bc_means) * self.action_decoder.scale

        motion_mask = valid_mask & (~is_terminal)
        loss_bc = self.bc_loss(bc_actions, gt_acts, means=bc_means, mask=motion_mask)
        loss_kl = (
            self.kl_loss(pp_state, pr_state)
            if self.use_plan
            else torch.zeros((), device=device, dtype=torch.float32)
        )

        loss_stop, stop_metrics = self.stop_head.compute_loss(
            vae_latent=vae_latent,
            ep_start_vae_latent=ep_start_vae_latent,
            ep_terminal_vae_latent=ep_terminal_vae_latent,
            lang_emb=lang_emb,
            geom_feats=geom_feats,
            ep_terminal_geom=ep_terminal_geom,
            ep_step=ep_step,
            ep_len=ep_len,
            valid_mask=valid_mask,
        )

        discounts = self.gamma * (1.0 - (is_terminal[1:] | (~valid_mask[1:])).float())
        rl_mask = valid_mask[:-1] & (~is_terminal[:-1]) & valid_mask[1:]

        if use_gt_rollout:
            # Stage 3A: GT BC + KL + std regularizer + Critic pretraining on GT transitions
            loss_actor = torch.zeros((), device=device, dtype=torch.float32)
            loss_entropy = torch.zeros((), device=device, dtype=torch.float32)
            loss_std_reg = 0.01 * F.mse_loss(bc_log_stds, torch.full_like(bc_log_stds, -1.5))

            v_hat, v_t = self.get_value(
                bc_obs.detach(),
                latent_goal_t.detach(),
                z_expert_t.detach() if z_expert_t is not None else None,
            )
            values = v_hat.squeeze(-1)
            target_list = [v_t[k].squeeze(-1) for k in range(t_len)]
            rewards_list: List[Tensor] = []
            for k in range(t_len):
                if k < t_len - 1:
                    r_k = F.cosine_similarity(bc_actions[k].detach(), gt_acts[k], dim=-1)
                else:
                    r_k = torch.zeros(b_sz, device=device, dtype=torch.float32)
                rewards_list.append(r_k)
            unnorm_returns = lambda_return(
                rewards_list, target_list, self.lambda_gae, self.gamma, discounts=discounts
            )
            loss_critic = self.critic_loss(values, unnorm_returns, mask=rl_mask)
            actions_out = bc_actions
            rewards_out = rewards_list
            with torch.no_grad():
                _sat = (bc_actions[:-1][rl_mask].abs() / self.action_decoder.scale) > 0.99 if rl_mask.any() else torch.zeros(1)
                self._last_rollout_metrics = {
                    "log_std_mean": float(bc_log_stds.mean().item()),
                    "log_std_min": float(bc_log_stds.min().item()),
                    "log_std_max": float(bc_log_stds.max().item()),
                    "tanh_sat_ratio": float(_sat.float().mean().item()),
                    "stop_prob_gt_pos": float(stop_metrics["stop_prob_gt_pos"].item()),
                    "stop_prob_gt_neg": float(stop_metrics["stop_prob_gt_neg"].item()),
                }
        else:
            # ------------ Branch 2: Stage 3B WM Imagination RL with z_learner ------------ #
            if self.use_plan:
                assert pp_dist is not None
                z_learner = pp_dist.rsample()
                if self.dist.dist == "discrete":
                    z_learner = torch.flatten(z_learner, start_dim=-2, end_dim=-1)
            else:
                z_learner = None

            (
                actions_out,
                log_probs,
                _means,
                rl_log_stds,
                entropy_stacked,
                values,
                target_buffer,
                rewards_out,
                wm_states_seq,
            ) = self._rollout_wm_imagination(
                vae_latent=vae_latent,
                latent_goal=latent_goal,
                sampled_plan=z_learner,
                raw_instructions_batch=raw_instructions,
                gt_acts=gt_acts,
                deterministic=False,
            )

            unnorm_returns = lambda_return(
                rewards_out, target_buffer, self.lambda_gae, self.gamma, discounts=discounts
            )
            loss_critic = self.critic_loss(values, unnorm_returns, mask=rl_mask)
            loss_actor = self.actor_loss(unnorm_returns, log_probs, values, mask=rl_mask)
            if rl_mask.any():
                loss_entropy = entropy_stacked[:-1, ..., :3][rl_mask].float().mean() * self.eta
            else:
                loss_entropy = 0.0 * entropy_stacked.float().sum()
            # Anchor all 4 log_std dims in Stage 3B to prevent entropy-bonus runaway and keep dim-3 alive for DDP
            loss_std_reg = 0.01 * F.mse_loss(
                rl_log_stds, torch.full_like(rl_log_stds, -1.5)
            )

            with torch.no_grad():
                _sat = (actions_out[:-1][rl_mask].abs() / self.action_decoder.scale) > 0.99 if rl_mask.any() else torch.zeros(1)
                wm_geom = _integrate_ego_geom_batch(actions_out, init_geom=geom_feats[0])
                _sh_was_training = self.stop_head.training
                self.stop_head.eval()
                try:
                    stop_logit_wm, _ = self.stop_head(
                        wm_states_seq,
                        ep_start_vae_latent,
                        lang_emb,
                        wm_geom,
                        ep_step,
                    )
                finally:
                    self.stop_head.train(_sh_was_training)
                starts_at_zero = (ep_step[0] == 0).unsqueeze(0)
                ep_mask = starts_at_zero if starts_at_zero.any() else torch.ones_like(starts_at_zero)
                wm_pos_mask = valid_mask & is_terminal & ep_mask
                wm_neg_mask = valid_mask & (ep_step <= (ep_len.unsqueeze(0) - 3)) & ep_mask
                wm_pos_prob = (
                    float(torch.sigmoid(stop_logit_wm[wm_pos_mask]).mean().item())
                    if wm_pos_mask.any()
                    else float("nan")
                )
                wm_neg_prob = (
                    float(torch.sigmoid(stop_logit_wm[wm_neg_mask]).mean().item())
                    if wm_neg_mask.any()
                    else float("nan")
                )
                self._last_rollout_metrics = {
                    "log_std_mean": float(rl_log_stds.mean().item()),
                    "log_std_min": float(rl_log_stds.min().item()),
                    "log_std_max": float(rl_log_stds.max().item()),
                    "tanh_sat_ratio": float(_sat.float().mean().item()),
                    "stop_prob_gt_pos": float(stop_metrics["stop_prob_gt_pos"].item()),
                    "stop_prob_gt_neg": float(stop_metrics["stop_prob_gt_neg"].item()),
                    "stop_prob_wm_pos": wm_pos_prob,
                    "stop_prob_wm_neg": wm_neg_prob,
                }

        losses = {
            "loss_critic": loss_critic,
            "loss_actor": loss_actor,
            "loss_entropy": loss_entropy,
            "loss_std_reg": loss_std_reg,
            "loss_kl": loss_kl,
            "loss_bc": loss_bc,
            "loss_stop": loss_stop,
            "loss_stop_bce": stop_metrics["loss_stop_bce"],
            "loss_stop_prog": stop_metrics["loss_stop_prog"],
        }
        return losses, rewards_out, unnorm_returns, actions_out, pp_state, pr_state, seq_feat

    def forward_val(
        self,
        codes: Tensor,
        latent_goal: Tensor,
        vae_latent: Tensor,
        raw_instructions: Optional[List[str]] = None,
        gt_acts: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
        is_terminal: Optional[Tensor] = None,
    ):
        t_len, b_sz = vae_latent.shape[:2]
        device = vae_latent.device
        if valid_mask is None:
            valid_mask = torch.ones((t_len, b_sz), device=device, dtype=torch.bool)
        if is_terminal is None:
            is_terminal = torch.zeros((t_len, b_sz), device=device, dtype=torch.bool)
            is_terminal[-1] = True

        if self.use_plan:
            pp_state = self.plan_proposal(codes[0], latent_goal)
            if self.dist.dist == "continuous":
                z_plan = pp_state.mean
            else:
                probs = torch.softmax(
                    pp_state.logit.reshape(b_sz, self.dist.category_size, self.dist.class_size),
                    dim=-1,
                )
                z_plan = torch.flatten(probs, start_dim=-2, end_dim=-1)

            if gt_acts is not None:
                pr_state, seq_feat = self.plan_recognition(
                    codes, gt_acts, latent_goal, valid_mask=valid_mask
                )
                loss_kl = self.kl_loss(pp_state, pr_state)
                pr_dist = self.dist.get_dist(pr_state)
                sampled_plan_pr = self.dist.sample_latent_plan(pr_dist)
            else:
                pr_state = None
                seq_feat = codes.mean(dim=0)
                loss_kl = torch.zeros((), device=device, dtype=torch.float32)
                sampled_plan_pr = None
        else:
            pp_state = None
            pr_state = None
            z_plan = None
            seq_feat = codes.mean(dim=0)
            loss_kl = torch.zeros((), device=device, dtype=torch.float32)
            sampled_plan_pr = None

        (
            actions,
            _log_probs,
            _means,
            _log_stds,
            _entropy,
            _values,
            target_buffer,
            rewards,
            predicted_states,
        ) = self._rollout_wm_imagination(
            vae_latent=vae_latent,
            latent_goal=latent_goal,
            sampled_plan=z_plan,
            raw_instructions_batch=raw_instructions,
            gt_acts=gt_acts,
            deterministic=True,
        )

        discounts = self.gamma * (1.0 - (is_terminal[1:] | (~valid_mask[1:])).float())
        unnorm_returns = lambda_return(
            rewards, target_buffer, self.lambda_gae, self.gamma, discounts=discounts
        )
        losses = {"loss_kl": loss_kl}
        return (
            losses,
            rewards,
            unnorm_returns,
            actions,
            pp_state,
            pr_state,
            seq_feat,
            z_plan,
            sampled_plan_pr,
            predicted_states,
        )

    def training_step(self, batch: Dict[str, Tensor], batch_idx: int):
        _step_t0 = time.time()
        traj_logger = TrajectoryLogger()
        if self.trajectory_counter == 0:
            traj_logger.start_new_trajectory(
                {"global_step": int(self.global_step), "batch_idx": batch_idx}
            )

        device = self.device
        critic_loss = torch.zeros((), device=device, dtype=torch.float32)
        actor_loss = torch.zeros((), device=device, dtype=torch.float32)
        entropy_loss = torch.zeros((), device=device, dtype=torch.float32)
        std_reg_loss = torch.zeros((), device=device, dtype=torch.float32)
        kl_loss = torch.zeros((), device=device, dtype=torch.float32)
        bc_loss = torch.zeros((), device=device, dtype=torch.float32)
        stop_loss = torch.zeros((), device=device, dtype=torch.float32)
        lang_clip_loss = torch.zeros((), device=device, dtype=torch.float32)

        actor_optimizer, critic_optimizer, stop_optimizer = self.optimizers()

        if self.trajectory_counter % self.target_update_interval == 0:
            self.critic.update_critic_target()

        batch_size: Dict[str, int] = {}
        total_bs = 0

        for self.modality_scope, dataset_batch in batch.items():
            if self.lwm_enabled and "vae_latent" in dataset_batch:
                self._reset_dfot_history()

            latents = dataset_batch["vae_latent"]
            assert latents.shape[-2:] == (32, 32), f"Training requires 32x32 latent; got {latents.shape}"
            latents_flat = torch.flatten(latents, start_dim=2)
            codes = self.perceptual_encoder(latents_flat)

            raw_instructions_batch = dataset_batch.get("lang_raw", None)
            lang_tensor = dataset_batch.get("lang", None)
            if lang_tensor is not None and lang_tensor.numel() > 0 and lang_tensor.shape[-1] > 0:
                lang_emb = lang_tensor
            elif raw_instructions_batch is not None:
                lang_emb = self.encode_raw_instructions(raw_instructions_batch)
            else:
                raise ValueError("Batch missing both 'lang' embeddings and 'lang_raw' instructions.")
            latent_goal = self.language_goal(lang_emb)

            use_gt_rollout = (
                self.gt_rollout_epochs > 0 and self.current_epoch < self.gt_rollout_epochs
            )

            losses, _rewards, _returns, ac_actions, _pp, _pr, seq_feat = self.forward_train(
                codes=codes,
                latent_goal=latent_goal,
                gt_acts=dataset_batch["rel_actions"],
                vae_latent=latents,
                raw_instructions=raw_instructions_batch,
                use_gt_rollout=use_gt_rollout,
                valid_mask=dataset_batch.get("valid_mask"),
                is_terminal=dataset_batch.get("is_terminal"),
                ep_step=dataset_batch.get("ep_step"),
                ep_len=dataset_batch.get("ep_len"),
                geom_feats=dataset_batch.get("geom_feats"),
                lang_emb=lang_emb,
                ep_start_vae_latent=dataset_batch.get("ep_start_vae_latent"),
                ep_terminal_vae_latent=dataset_batch.get("ep_terminal_vae_latent"),
                ep_terminal_geom=dataset_batch.get("ep_terminal_geom"),
            )

            if "lang" in self.modality_scope and "use_for_aux_lang_loss" in dataset_batch:
                if not torch.any(dataset_batch["use_for_aux_lang_loss"]):
                    batch_size["aux_lang"] = 1
                else:
                    batch_size["aux_lang"] = int(torch.sum(dataset_batch["use_for_aux_lang_loss"]).detach().item())
                if self.use_clip_auxiliary_loss:
                    lang_clip_loss = lang_clip_loss + self.clip_auxiliary_loss(
                        seq_feat, latent_goal, dataset_batch["use_for_aux_lang_loss"]
                    )

            critic_loss = critic_loss + losses["loss_critic"]
            actor_loss = actor_loss + losses["loss_actor"]
            entropy_loss = entropy_loss + losses["loss_entropy"]
            std_reg_loss = std_reg_loss + losses["loss_std_reg"]
            kl_loss = kl_loss + losses["loss_kl"]
            bc_loss = bc_loss + losses["loss_bc"]
            stop_loss = stop_loss + losses["loss_stop"]
            bs_cur = dataset_batch["rel_actions"].shape[1]
            batch_size[self.modality_scope] = bs_cur
            total_bs += bs_cur

            try:
                with torch.no_grad():
                    vm = dataset_batch.get("valid_mask")
                    it = dataset_batch.get("is_terminal")
                    if vm is not None and it is not None:
                        m_mask = (vm & (~it))[:-1]
                    else:
                        m_mask = torch.ones_like(ac_actions[:-1, :, 0], dtype=torch.bool)
                    if m_mask.any():
                        diffs_train = (dataset_batch["rel_actions"][:-1] - ac_actions[:-1])[m_mask]
                        mse_dx_train = (diffs_train[..., 0] ** 2).mean()
                        mse_dy_train = (diffs_train[..., 1] ** 2).mean()
                        mse_dyaw_train = (diffs_train[..., 2] ** 2).mean()
                        mse_wo_dt_train = (diffs_train[..., :3] ** 2).mean()
                        self.log(f"train/action_mse_dx_{self.modality_scope}", mse_dx_train, on_step=False, on_epoch=True, batch_size=bs_cur)
                        self.log(f"train/action_mse_dy_{self.modality_scope}", mse_dy_train, on_step=False, on_epoch=True, batch_size=bs_cur)
                        self.log(f"train/action_mse_dyaw_{self.modality_scope}", mse_dyaw_train, on_step=False, on_epoch=True, batch_size=bs_cur)
                        self.log(f"train/action_mse_wo_dt_{self.modality_scope}", mse_wo_dt_train, on_step=False, on_epoch=True, batch_size=bs_cur)
            except Exception:
                pass

        num_modalities = max(len(batch), 1)
        critic_loss = critic_loss / num_modalities
        actor_loss = actor_loss / num_modalities
        entropy_loss = entropy_loss / num_modalities
        std_reg_loss = std_reg_loss / num_modalities
        kl_loss = kl_loss / num_modalities
        bc_loss = bc_loss / num_modalities
        stop_loss = stop_loss / num_modalities
        loss_policy = actor_loss + bc_loss + kl_loss - entropy_loss + std_reg_loss

        if self.use_clip_auxiliary_loss:
            lang_clip_loss = lang_clip_loss / num_modalities
            loss_policy = loss_policy + self.clip_auxiliary_loss_beta * lang_clip_loss
            self.log(
                "train/lang_clip_loss",
                self.clip_auxiliary_loss_beta * lang_clip_loss,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size.get("aux_lang", total_bs),
                sync_dist=True,
            )

        critic_optimizer.zero_grad()
        self.manual_backward(critic_loss)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        critic_optimizer.step()

        actor_optimizer.zero_grad()
        self.manual_backward(loss_policy)
        torch.nn.utils.clip_grad_norm_(self.actor_params, self.grad_clip)
        actor_optimizer.step()

        stop_optimizer.zero_grad()
        self.manual_backward(stop_loss)
        torch.nn.utils.clip_grad_norm_(self.stop_head.parameters(), 1.0)
        stop_optimizer.step()

        self.log("train/critic_loss", critic_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/kl_loss", kl_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/actor_loss", actor_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/bc_loss", bc_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/entropy_loss", entropy_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/std_reg_loss", std_reg_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/stop_loss", stop_loss, on_step=True, on_epoch=False, batch_size=total_bs)
        self.log("train/policy_loss", loss_policy, on_step=True, on_epoch=False, batch_size=total_bs)
        for _mk, _mv in self._last_rollout_metrics.items():
            if math.isfinite(_mv):
                self.log(f"train/{_mk}", _mv, on_step=True, on_epoch=False, batch_size=total_bs)

        if os.environ.get("LCVN_AC_LOG_STEPS", "0") == "1" and int(getattr(self, "global_rank", 0)) == 0:
            _dt = time.time() - _step_t0
            _mse = float(mse_wo_dt_train.item()) if "mse_wo_dt_train" in locals() else float("nan")
            print(
                f"[STEP ep={self.current_epoch} b={batch_idx} tc={self.trajectory_counter} gt={use_gt_rollout}] "
                f"actor={actor_loss.item():.4f} bc={bc_loss.item():.4f} critic={critic_loss.item():.4f} "
                f"kl={kl_loss.item():.4f} stop={stop_loss.item():.4f} mse={_mse:.4f} "
                f"log_std_mean={self._last_rollout_metrics.get('log_std_mean', float('nan')):.3f} "
                f"stop_gt=({self._last_rollout_metrics.get('stop_prob_gt_pos', float('nan')):.3f}/"
                f"{self._last_rollout_metrics.get('stop_prob_gt_neg', float('nan')):.3f}) "
                f"stop_wm=({self._last_rollout_metrics.get('stop_prob_wm_pos', float('nan')):.3f}/"
                f"{self._last_rollout_metrics.get('stop_prob_wm_neg', float('nan')):.3f}) "
                f"sat={self._last_rollout_metrics.get('tanh_sat_ratio', float('nan')):.3f} "
                f"dt={_dt:.2f}s",
                flush=True,
            )

        if self.trajectory_counter == 0:
            traj_logger.finish_trajectory()
        self.trajectory_counter += 1

    def validation_step(self, batch: Dict[str, Tensor], batch_idx: int):
        batch_size: Dict[str, int] = {}
        output = {}
        save_validation = os.environ.get("LCVN_AC_SAVE_VALIDATION", "0") == "1"

        for self.modality_scope, dataset_batch in batch.items():
            if self.lwm_enabled and "vae_latent" in dataset_batch:
                self._reset_dfot_history()
            latents = dataset_batch["vae_latent"]
            assert latents.shape[-2:] == (32, 32), f"Validation requires 32x32 latent; got {latents.shape}"
            latents_flat = torch.flatten(latents, start_dim=2)
            codes = self.perceptual_encoder(latents_flat)

            raw_instructions_batch = dataset_batch.get("lang_raw", None)
            lang_tensor = dataset_batch.get("lang", None)
            if lang_tensor is not None and lang_tensor.numel() > 0 and lang_tensor.shape[-1] > 0:
                lang_emb = lang_tensor
            elif raw_instructions_batch is not None:
                lang_emb = self.encode_raw_instructions(raw_instructions_batch)
            else:
                raise ValueError("Validation batch missing both 'lang' and 'lang_raw'.")
            latent_goal = self.language_goal(lang_emb)

            rel_actions = dataset_batch.get("rel_actions")
            if rel_actions is None and isinstance(dataset_batch.get("actions"), dict):
                rel_actions = dataset_batch["actions"].get("rel_actions")

            (
                losses,
                rewards,
                returns,
                ac_actions,
                _pp_state,
                _pr_state,
                seq_feat,
                sampled_plan_pp,
                sampled_plan_pr,
                predicted_states,
            ) = self.forward_val(
                codes=codes,
                latent_goal=latent_goal,
                vae_latent=latents,
                raw_instructions=raw_instructions_batch,
                gt_acts=rel_actions,
                valid_mask=dataset_batch.get("valid_mask"),
                is_terminal=dataset_batch.get("is_terminal"),
            )

            if rel_actions is None:
                rel_actions = torch.zeros_like(ac_actions)

            bs_cur = rel_actions.shape[1]
            batch_size[self.modality_scope] = bs_cur

            if save_validation:
                try:
                    import json as _json

                    rank = getattr(getattr(self, "trainer", None), "global_rank", getattr(self, "global_rank", 0))
                    save_root_base = Path(os.environ.get("LCVN_AC_VALIDATION_SAVE_ROOT", "nwm_prediction/validation"))
                    save_root = save_root_base / f"rank_{rank}"
                    save_root.mkdir(parents=True, exist_ok=True)
                    B = ac_actions.shape[1]
                    T = ac_actions.shape[0]
                    idx_tensor = dataset_batch.get("idx")
                    for b in range(B):
                        sample_id = int(idx_tensor[b].item()) if idx_tensor is not None else b
                        sample_dir = save_root / f"batch_{batch_idx}" / self.modality_scope / f"sample_{sample_id}"
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        with open(sample_dir / "actions_pred.json", "w", encoding="utf-8") as _fp:
                            _fp.write(_json.dumps([ac_actions[t, b].detach().cpu().numpy().tolist() for t in range(T)], indent=2))
                        with open(sample_dir / "actions_gt.json", "w", encoding="utf-8") as _fp:
                            _fp.write(_json.dumps([rel_actions[t, b].detach().cpu().numpy().tolist() for t in range(T)], indent=2))
                        if predicted_states is not None:
                            torch.save(predicted_states[:, b].detach().cpu(), sample_dir / "latents_pred.pt")
                except Exception as e:
                    logger.error(f"Validation saving error: {e}")

            if "lang" in self.modality_scope and self.use_clip_auxiliary_loss:
                val_pred_clip_loss = self.clip_auxiliary_loss(
                    seq_feat, latent_goal, dataset_batch["use_for_aux_lang_loss"]
                )
                self.log("val/lang_clip_loss", val_pred_clip_loss, on_step=False, on_epoch=True, batch_size=bs_cur)

            act_mse = action_mse(rel_actions[:-1], ac_actions[:-1])
            with torch.no_grad():
                diffs = rel_actions[:-1] - ac_actions[:-1]
                self.log(f"val/action_mse_dx_{self.modality_scope}", (diffs[..., 0] ** 2).mean(), on_step=False, on_epoch=True, batch_size=bs_cur)
                self.log(f"val/action_mse_dy_{self.modality_scope}", (diffs[..., 1] ** 2).mean(), on_step=False, on_epoch=True, batch_size=bs_cur)
                self.log(f"val/action_mse_dyaw_{self.modality_scope}", (diffs[..., 2] ** 2).mean(), on_step=False, on_epoch=True, batch_size=bs_cur)
                self.log(f"val/action_mse_wo_dt_{self.modality_scope}", (diffs[..., :3] ** 2).mean(), on_step=False, on_epoch=True, batch_size=bs_cur)

            self.log(f"val/kl_loss_{self.modality_scope}", losses["loss_kl"], on_step=False, on_epoch=True, batch_size=bs_cur)
            self.log(f"val/return-unnorm_{self.modality_scope}", returns.mean(), on_step=False, on_epoch=True, batch_size=bs_cur)
            self.log(f"val/reward-latent_{self.modality_scope}", torch.stack(rewards[:-1]).mean(), on_step=False, on_epoch=True, batch_size=bs_cur)
            self.log(f"val/action_mse_{self.modality_scope}", sum(act_mse) / len(act_mse), on_step=False, on_epoch=True, batch_size=bs_cur)

            if sampled_plan_pp is not None:
                output[f"sampled_plan_pp_{self.modality_scope}"] = sampled_plan_pp
            if sampled_plan_pr is not None:
                output[f"sampled_plan_pr_{self.modality_scope}"] = sampled_plan_pr
            output[f"idx_{self.modality_scope}"] = dataset_batch["idx"]
        return output

    def critic_loss(self, values: Tensor, returns: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is not None:
            if mask.any():
                return 0.5 * F.mse_loss(values[:-1][mask], returns.detach()[:-1][mask])
            return 0.0 * values[:-1].sum()
        return 0.5 * F.mse_loss(values[:-1], returns.detach()[:-1])

    def actor_loss(
        self,
        returns: Tensor,
        log_probs: Optional[Tensor] = None,
        values: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if log_probs is not None:
            raw_adv = (returns[:-1] - values[:-1]).detach() if values is not None else returns[:-1].detach()
            if mask is not None:
                if not mask.any():
                    return 0.0 * log_probs[:-1].sum()
                adv_valid = raw_adv[mask]
                if adv_valid.numel() > 1:
                    adv_norm = (adv_valid - adv_valid.mean()) / adv_valid.std().clamp(min=0.1)
                else:
                    adv_norm = adv_valid - adv_valid.mean()
                return self.actor_alpha * -(log_probs[:-1][mask] * adv_norm).mean()
            if raw_adv.numel() > 1:
                raw_adv = (raw_adv - raw_adv.mean()) / raw_adv.std().clamp(min=0.1)
            return self.actor_alpha * -(log_probs[:-1] * raw_adv).mean()
        return self.actor_alpha * (-returns[:-1]).mean()

    def bc_loss(
        self,
        acts: Optional[Tensor],
        gt_acts: Tensor,
        means: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if means is not None:
            scale = self.action_decoder.scale
            gt_normalized = (gt_acts / scale).clamp(-0.98, 0.98)
            gt_pretanh = torch.atanh(gt_normalized)
            if mask is not None:
                if mask.any():
                    return self.bc_alpha * F.mse_loss(means[mask], gt_pretanh[mask])
                return 0.0 * means.sum()
            return self.bc_alpha * F.mse_loss(means[:-1], gt_pretanh[:-1])
        assert acts is not None
        if mask is not None:
            if mask.any():
                return self.bc_alpha * F.mse_loss(acts[mask], gt_acts[mask])
            return 0.0 * acts.sum()
        return self.bc_alpha * F.mse_loss(acts[:-1], gt_acts[:-1])

    def entropy_loss(self, entropy: Tensor) -> Tensor:
        return entropy.mean() * self.eta

    def _state_to_float32(self, state: State) -> State:
        if hasattr(state, "mean"):
            return type(state)(state.mean.float(), state.std.float())
        return type(state)(state.logit.float())

    def kl_loss(self, pp_state: State, pr_state: State) -> Tensor:
        """Compute float32 balanced KL with linear warmup, free-bits on kl_rhs, and N(0, I) prior anchor."""
        pp_f32 = self._state_to_float32(pp_state)
        pr_f32 = self._state_to_float32(pr_state)

        pp_dist = self.dist.get_dist(pp_f32)
        pr_dist = self.dist.get_dist(pr_f32)
        pr_det_dist = self.dist.get_dist(self.dist.detach_state(pr_f32))
        pp_det_dist = self.dist.get_dist(self.dist.detach_state(pp_f32))

        kl_lhs = D.kl_divergence(pr_det_dist, pp_dist).mean()
        kl_rhs_raw = D.kl_divergence(pr_dist, pp_det_dist)
        if self.kl_free_bits > 0.0:
            kl_rhs = torch.clamp(kl_rhs_raw, min=self.kl_free_bits).mean()
        else:
            kl_rhs = kl_rhs_raw.mean()

        alpha = self.kl_balancing_mix
        kl_core = alpha * kl_lhs + (1.0 - alpha) * kl_rhs

        if self.prior_anchor_beta > 0.0 and hasattr(pp_f32, "mean"):
            std_normal = D.Independent(
                D.Normal(torch.zeros_like(pp_f32.mean), torch.ones_like(pp_f32.std)), 1
            )
            prior_anchor = D.kl_divergence(pp_dist, std_normal).mean()
            kl_core = kl_core + self.prior_anchor_beta * prior_anchor

        warmup_scale = 1.0
        if self.kl_warmup_epochs > 0:
            warmup_scale = min(1.0, float(self.current_epoch + 1) / float(self.kl_warmup_epochs))
        return kl_core * self.kl_beta * warmup_scale

    def clip_auxiliary_loss(self, seq_vis_feat, encoded_lang, use_for_aux_loss):
        assert self.use_clip_auxiliary_loss
        skip_batch = False
        if use_for_aux_loss is not None:
            if not torch.any(use_for_aux_loss):
                skip_batch = True
                seq_vis_feat = seq_vis_feat[0:1]
                encoded_lang = encoded_lang[0:1]
            else:
                seq_vis_feat = seq_vis_feat[use_for_aux_loss]
                encoded_lang = encoded_lang[use_for_aux_loss]
        image_features, lang_features = self.proj_vis_lang(seq_vis_feat, encoded_lang)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = lang_features / lang_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        labels = torch.arange(logits_per_image.shape[0], device=text_features.device)
        loss = (cross_entropy(logits_per_image, labels) + cross_entropy(logits_per_text, labels)) / 2.0
        if skip_batch:
            loss = loss * 0.0
        return loss

    def get_value(self, x_c: Tensor, x_g: Tensor, x_p: Optional[Tensor] = None) -> Tensor:
        x = torch.cat([x_c, x_g, x_p], dim=-1) if x_p is not None else torch.cat([x_c, x_g], dim=-1)
        return self.critic(x)

    def get_pp_plan(self, latent_obs: Tensor, latent_goal: Tensor) -> Optional[Tensor]:
        if not self.use_plan:
            return None
        with torch.no_grad():
            code = self.perceptual_encoder(latent_obs)
            pp_state = self.plan_proposal(code, latent_goal)
            pp_dist = self.dist.get_dist(pp_state)
            return self.dist.sample_latent_plan(pp_dist)

    @rank_zero_only
    def on_train_epoch_start(self) -> None:
        logger.info(f"Start training epoch {self.current_epoch}")

    @rank_zero_only
    def on_validation_epoch_start(self) -> None:
        log_rank_0(f"Start validation epoch {self.current_epoch}")

    def on_save_checkpoint(self, checkpoint):
        keys_to_remove = [
            key
            for key in list(checkpoint["state_dict"].keys())
            if key.startswith("clip.") or key.startswith("dfot_inferencer.")
        ]
        for key in keys_to_remove:
            del checkpoint["state_dict"][key]
        if "hyper_parameters" in checkpoint and isinstance(checkpoint["hyper_parameters"], dict):
            checkpoint["hyper_parameters"] = _resolve_hp_tree(checkpoint["hyper_parameters"])

    @torch.no_grad()
    def predict_action_sequence(
        self,
        initial_obs: Tensor,
        language_embedding: Optional[Tensor] = None,
        max_steps: int = 64,
        stop_threshold: float = 0.55,
        stop_patience: int = 2,
        min_steps: int = 1,
        raw_instruction: Optional[str] = None,
        deterministic: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Leak-free open-loop rollout from initial latent (or RGB via DFoT ImageVAE) + instruction.
        Uses StopHead check-before-emit (1 <= len <= max_steps) and pure ego WM passthrough.
        """
        self.eval()
        self._ensure_dfot_inferencer()
        self._reset_dfot_history()

        obs = initial_obs.to(self.device)
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if obs.shape[1] == 3:
            vae = self.dfot_inferencer._ensure_vae()
            vae_p = next(vae.parameters())
            v_state_cur = vae.encode(obs.to(device=vae_p.device, dtype=vae_p.dtype)).latent_dist.sample().float().to(self.device)
        else:
            v_state_cur = obs.float()

        s_0 = v_state_cur
        b_sz = s_0.shape[0]
        assert b_sz == 1, f"predict_action_sequence expects batch_size=1, got {b_sz}"

        raw_inst_list = [raw_instruction if isinstance(raw_instruction, str) else ""]
        if language_embedding is None:
            lang_emb = self.encode_raw_instructions(raw_inst_list)
        else:
            lang_emb = language_embedding.to(self.device).float()
            if lang_emb.dim() == 1:
                lang_emb = lang_emb.unsqueeze(0)

        code_0 = self.perceptual_encoder(torch.flatten(s_0, start_dim=1))
        latent_goal = self.language_goal(lang_emb)

        if self.use_plan:
            pp_state = self.plan_proposal(code_0, latent_goal)
            if deterministic and self.dist.dist == "continuous":
                sampled_plan = pp_state.mean
            elif deterministic and self.dist.dist == "discrete":
                probs = torch.softmax(
                    pp_state.logit.reshape(b_sz, self.dist.category_size, self.dist.class_size), dim=-1
                )
                sampled_plan = torch.flatten(probs, start_dim=-2, end_dim=-1)
            else:
                sampled_plan = self.dist.sample_latent_plan(self.dist.get_dist(pp_state))
        else:
            sampled_plan = None

        cached_i_clip = (
            self.dfot_inferencer.encode_instructions(raw_inst_list, b_sz)
            if self.dfot_inferencer is not None and hasattr(self.dfot_inferencer, "encode_instructions")
            else None
        )
        v_0_cached = self.stop_head.encode_visual(s_0)
        g_lang_cached = self.stop_head.encode_lang(lang_emb)

        net_x, net_y, net_yaw = 0.0, 0.0, 0.0
        cum_len, cum_abs_yaw = 0.0, 0.0
        patience_cnt = 0
        predicted_steps: List[Dict[str, Any]] = []

        for step_idx in range(int(max_steps)):
            denom = cum_len + 1e-3
            geom_t = torch.tensor(
                [[
                    math.sin(net_yaw),
                    math.cos(net_yaw) - 1.0,
                    net_x / denom,
                    net_y / denom,
                    min(max(cum_abs_yaw / math.pi, 0.0), 2.0),
                ]],
                device=self.device,
                dtype=torch.float32,
            )
            step_t = torch.tensor([step_idx], device=self.device, dtype=torch.long)
            stop_logit, prog_logit = self.stop_head(
                v_state_cur,
                None,
                None,
                geom_t,
                step_t,
                v_0_cached=v_0_cached,
                g_lang_cached=g_lang_cached,
            )
            stop_prob = float(torch.sigmoid(stop_logit).item())

            if step_idx >= int(min_steps):
                if stop_prob >= float(stop_threshold):
                    patience_cnt += 1
                    if patience_cnt >= int(stop_patience):
                        break
                else:
                    patience_cnt = 0

            flat = torch.flatten(v_state_cur, start_dim=1)
            current_feature = self.perceptual_encoder(flat) if self.use_encoded_obs_for_ac else flat
            if deterministic:
                _, means = self.action_decoder(current_feature, latent_goal, sampled_plan)
                continuous_action = torch.tanh(means) * self.action_decoder.scale
            else:
                continuous_action, _, _, _ = self.action_decoder.get_action(
                    current_feature, latent_goal, sampled_plan
                )

            predicted_steps.append(
                {
                    "action": continuous_action,
                    "latent": v_state_cur,
                    "stop_prob": stop_prob,
                    "prog_pred": float(torch.sigmoid(prog_logit).item()),
                }
            )

            dx_e = float(continuous_action[0, 0].item())
            dy_e = float(continuous_action[0, 1].item())
            dyaw = float(continuous_action[0, 2].item())
            c = math.cos(net_yaw)
            s = math.sin(net_yaw)
            net_x += c * dx_e - s * dy_e
            net_y += s * dx_e + c * dy_e
            net_yaw += math.atan2(math.sin(dyaw), math.cos(dyaw))
            cum_len += math.hypot(dx_e, dy_e)
            cum_abs_yaw += abs(dyaw)

            if step_idx + 1 < int(max_steps):
                v_state_cur = self.nwm_step(
                    current_vae_latent=v_state_cur,
                    action_batch=continuous_action,
                    raw_instructions_batch=raw_inst_list,
                    i_clip=cached_i_clip,
                )

        return predicted_steps
