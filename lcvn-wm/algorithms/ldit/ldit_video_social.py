"""
DFoT Video model for Social Navigation.
Implements 4-branch continuous-Fourier MLP encoding for delta conditions and
optional token-level instruction cross-attention.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf, open_dict
from transformers import get_scheduler

from utils.distributed_utils import rank_zero_print
from utils.print_utils import cyan
from .ldit_video import DFoTVideo


class IdentityWithMask(nn.Module):
    """Apply boolean dropout mask (True = zero out) and optional training dropout."""

    def __init__(self, dropout_prob: float = 0.0):
        super().__init__()
        self.dropout_prob = float(dropout_prob)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is not None:
            mask_bool = mask.to(device=x.device, dtype=torch.bool)
            while mask_bool.ndim < x.ndim:
                mask_bool = mask_bool.unsqueeze(-1)
            x = torch.where(mask_bool, torch.zeros_like(x), x)
        elif self.training and self.dropout_prob > 0.0:
            drop_mask = torch.rand(x.shape[0], device=x.device) < self.dropout_prob
            while drop_mask.ndim < x.ndim:
                drop_mask = drop_mask.unsqueeze(-1)
            x = torch.where(drop_mask, torch.zeros_like(x), x)
        return x


class MLPConditionEncoder(nn.Module):
    """
    4-branch continuous-Fourier + independent-MLP encoder for [dx, dy, dyaw, dt].
    Computes sinusoidal features in float32 (non-persistent buffer) and calibrates
    initial weight std to match noise_level_pos_embedding L2 norm (~2.62).
    """

    def __init__(
        self,
        dx_dim: int = 352,
        dy_dim: int = 352,
        dyaw_dim: int = 352,
        dt_dim: int = 96,
        freq_dim: int = 256,
        freq_scale: float = 100.0,
        max_period: float = 200.0,
        output_dim: int = 1152,
    ):
        super().__init__()
        if freq_dim % 2 != 0:
            raise ValueError(f"freq_dim must be even, got {freq_dim}")
        if dx_dim + dy_dim + dyaw_dim + dt_dim != output_dim:
            raise ValueError(
                f"Branch dims ({dx_dim} + {dy_dim} + {dyaw_dim} + {dt_dim}) "
                f"must equal output_dim ({output_dim})"
            )

        self.dx_dim = int(dx_dim)
        self.dy_dim = int(dy_dim)
        self.dyaw_dim = int(dyaw_dim)
        self.dt_dim = int(dt_dim)
        self.freq_dim = int(freq_dim)
        self.freq_scale = float(freq_scale)
        self.max_period = float(max_period)
        self.output_dim = int(output_dim)

        half_dim = self.freq_dim // 2
        denom = max(half_dim - 1, 1)
        exponent = (
            -math.log(self.max_period)
            * torch.arange(half_dim, dtype=torch.float32)
            / denom
        )
        freqs = self.freq_scale * torch.exp(exponent)
        self.register_buffer("freqs", freqs, persistent=False)

        def _make_branch(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(self.freq_dim, out_dim),
                nn.SiLU(),
                nn.Linear(out_dim, out_dim),
            )

        self.dx_encoder = _make_branch(self.dx_dim)
        self.dy_encoder = _make_branch(self.dy_dim)
        self.dyaw_encoder = _make_branch(self.dyaw_dim)
        self.dt_encoder = _make_branch(self.dt_dim)

        # Match TimestepEmbedding(256, 1152) initial L2 norm (~2.62)
        target_l2 = 2.62
        sum_sq = (
            self.dx_dim**2 + self.dy_dim**2 + self.dyaw_dim**2 + self.dt_dim**2
        )
        init_std = ((target_l2**2) / (0.26 * half_dim * sum_sq)) ** 0.25
        for branch in (
            self.dx_encoder,
            self.dy_encoder,
            self.dyaw_encoder,
            self.dt_encoder,
        ):
            for module in branch:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=init_std)
                    nn.init.zeros_(module.bias)

    def _fourier_encode(self, scalar: torch.Tensor) -> torch.Tensor:
        phase = scalar.float() * self.freqs.float()
        emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        return emb.to(dtype=scalar.dtype)

    def forward(self, conditions: torch.Tensor) -> torch.Tensor:
        dx_emb = self.dx_encoder(self._fourier_encode(conditions[..., 0:1]))
        dy_emb = self.dy_encoder(self._fourier_encode(conditions[..., 1:2]))
        dyaw_emb = self.dyaw_encoder(self._fourier_encode(conditions[..., 2:3]))
        dt_emb = self.dt_encoder(self._fourier_encode(conditions[..., 3:4]))
        return torch.cat([dx_emb, dy_emb, dyaw_emb, dt_emb], dim=-1)


class LDiTVideoSocial(DFoTVideo):
    def __init__(self, cfg: DictConfig):
        # Read instruction & frame config before super().__init__ creates the backbone
        self.action_frame = str(getattr(cfg, "action_frame", "ego"))
        if self.action_frame not in ("ego", "world"):
            raise ValueError(
                f"Unsupported action_frame={self.action_frame!r}; expected 'ego' or 'world'."
            )
        self.use_language = getattr(cfg, "use_language", False)
        language_layers = list(getattr(cfg, "language_layers", list(range(28))))
        clip_model = getattr(cfg, "clip_model", "openai/clip-vit-large-patch14")
        self.language_dropout = float(getattr(cfg, "language_dropout", 0.0))
        self.backbone_lr_scale = float(getattr(cfg, "backbone_lr_scale", 1.0))
        init_weights_from_cfg = getattr(cfg, "init_weights_from", None)
        ca_gate_init_cfg = getattr(cfg, "ca_gate_init", None)
        if ca_gate_init_cfg is None:
            ca_gate_init = 0.0 if init_weights_from_cfg else 1.0
        else:
            ca_gate_init = float(ca_gate_init_cfg)

        if self.use_language:
            depth = getattr(cfg.backbone, "depth", 28)
            invalid_layers = [l for l in language_layers if l >= depth]
            if invalid_layers:
                raise ValueError(
                    f"language_layers {invalid_layers} exceed backbone depth {depth}. "
                    f"Valid range: 0 to {depth - 1}."
                )
            with open_dict(cfg):
                cfg.backbone.use_language = True
                cfg.backbone.language_layers = language_layers
                cfg.backbone.ca_gate_init = ca_gate_init

        super().__init__(cfg)

        cond_cfg = getattr(cfg, "mlp_encoder", None)
        if cond_cfg is None:
            raise ValueError(
                "mlp_encoder must be provided in algorithm config for social mode"
            )
        self.mlp_encoder = MLPConditionEncoder(
            dx_dim=int(cond_cfg.dx_dim),
            dy_dim=int(cond_cfg.dy_dim),
            dyaw_dim=int(cond_cfg.dyaw_dim),
            dt_dim=int(cond_cfg.dt_dim),
            freq_dim=int(getattr(cond_cfg, "freq_dim", 256)),
            freq_scale=float(getattr(cond_cfg, "freq_scale", 100.0)),
            max_period=float(getattr(cond_cfg, "max_period", 200.0)),
            output_dim=int(cond_cfg.output_dim),
        )
        self._replace_external_cond_embedding()

        # Initialize frozen CLIP text encoder + single-layer trainable projection if enabled
        if self.use_language:
            from transformers import CLIPTextModel, CLIPTokenizer

            self.tokenizer = CLIPTokenizer.from_pretrained(clip_model)
            self.clip_encoder = CLIPTextModel.from_pretrained(
                clip_model, use_safetensors=True
            )
            self.clip_encoder.eval()
            for param in self.clip_encoder.parameters():
                param.requires_grad = False

            clip_dim = self.clip_encoder.config.hidden_size
            hidden_size = int(cond_cfg.output_dim)
            self.clip_projection = nn.Sequential(
                nn.Linear(clip_dim, hidden_size),
                nn.LayerNorm(hidden_size, eps=1e-6),
            )
            nn.init.xavier_uniform_(self.clip_projection[0].weight)
            nn.init.zeros_(self.clip_projection[0].bias)

        # Optional weights-only warm-start
        init_weights_from = getattr(cfg, "init_weights_from", None)
        if init_weights_from:
            self._warm_start_from_checkpoint(str(init_weights_from))

        print("=" * 80)
        print("DFoT Social Navigation Model Initialized")
        print(f"  Action frame: {self.action_frame}")
        print(f"  Condition encoder: 4-branch Fourier+MLP [4D -> {cond_cfg.output_dim}D]")
        print(
            f"  - Branch dims: dx={cond_cfg.dx_dim}, dy={cond_cfg.dy_dim}, "
            f"dyaw={cond_cfg.dyaw_dim}, dt={cond_cfg.dt_dim} "
            f"(freq_dim={self.mlp_encoder.freq_dim}, "
            f"freq_scale={self.mlp_encoder.freq_scale}, "
            f"max_period={self.mlp_encoder.max_period})"
        )
        if self.use_language:
            print(f"  Language conditioning: ENABLED (token-level CLIP -> {clip_model})")
            print(f"  - Cross-attention layers ({len(language_layers)}): {language_layers}")
            print(
                f"  - Language dropout: {self.language_dropout}, "
                f"backbone_lr_scale: {self.backbone_lr_scale}"
            )
            print(
                f"  - Projection: Linear({clip_dim} -> {cond_cfg.output_dim}) + LayerNorm"
            )
        if init_weights_from:
            print(f"  Warm-start weights loaded from: {init_weights_from}")
        print("=" * 80)

    def _warm_start_from_checkpoint(self, ckpt_path: str) -> None:
        """
        Load pretrained weights (preferring EMA weights if available) into matching
        layers while keeping newly added language modules at their configured init.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = dict(ckpt.get("state_dict", ckpt))

        opt_states = ckpt.get("optimizer_states", [])
        if opt_states and isinstance(opt_states[0], dict) and opt_states[0].get("ema"):
            ema_weights = opt_states[0]["ema"]
            src_keys = [
                k for k in raw_sd.keys() if k.startswith("diffusion_model.")
            ] + [
                k for k in raw_sd.keys() if k.startswith("mlp_encoder.")
            ]
            if len(src_keys) == len(ema_weights) and all(
                raw_sd[k].shape == w.shape for k, w in zip(src_keys, ema_weights)
            ):
                for k, w in zip(src_keys, ema_weights):
                    raw_sd[k] = w
                print(f"[WarmStart] Applied {len(ema_weights)} EMA weights from {ckpt_path}")
            else:
                print(
                    f"[WarmStart] Warning: EMA count/shape mismatch "
                    f"({len(src_keys)} vs {len(ema_weights)}), falling back to raw state_dict"
                )

        cleaned_sd = {}
        for k, v in raw_sd.items():
            nk = k.replace("diffusion_model._orig_mod.", "diffusion_model.", 1)
            cleaned_sd[nk] = v

        missing, unexpected = self.load_state_dict(cleaned_sd, strict=False)
        if unexpected:
            raise RuntimeError(f"[WarmStart] Unexpected keys in {ckpt_path}: {unexpected[:10]}")
        non_lang_missing = [
            k
            for k in missing
            if not (
                k.startswith("clip_encoder.")
                or k.startswith("clip_projection.")
                or ".ca." in k
                or ".norm_ca." in k
                or k.endswith(".gamma_ca")
            )
        ]
        non_lang_missing = [
            k for k in non_lang_missing if self._should_include_in_checkpoint(k)
        ]
        if non_lang_missing:
            raise RuntimeError(
                f"[WarmStart] Unexpected missing backbone keys: {non_lang_missing[:10]}"
            )
        print(
            f"[WarmStart] Loaded {len(cleaned_sd)} pretrained tensors; "
            f"{len(missing)} new/buffer keys kept at fresh init."
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.use_language and hasattr(self, "clip_encoder"):
            self.clip_encoder.eval()
        return self

    def _replace_external_cond_embedding(self):
        model = getattr(self.diffusion_model, "_orig_mod", self.diffusion_model).model
        if hasattr(model, "external_cond_embedding"):
            dropout_prob = float(
                getattr(self.cfg.backbone, "external_cond_dropout", 0.0)
            )
            model.external_cond_embedding = IdentityWithMask(dropout_prob=dropout_prob)
        else:
            print("Warning: backbone has no external_cond_embedding attribute")

    def encode_language(
        self, instructions: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode instruction strings into token-level CLIP features and attention masks.
        Masks out BOS (index 0) when L > 1 while preserving CLIP encoder inputs and
        guarding against all-False rows to prevent SDPA NaNs.
        """
        inst_list = list(instructions)
        if self.training and self.language_dropout > 0.0:
            drop_flags = torch.rand(len(inst_list)) < self.language_dropout
            inst_list = [
                "" if drop else s for s, drop in zip(inst_list, drop_flags.tolist())
            ]

        inputs = self.tokenizer(
            inst_list,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)

        self.clip_encoder.eval()
        with torch.no_grad():
            text_features = self.clip_encoder(**inputs).last_hidden_state  # (B, L, clip_dim)

        projected = self.clip_projection(text_features)  # (B, L, hidden_size)
        attn_mask = inputs["attention_mask"].to(dtype=torch.bool).clone()  # (B, L)
        if attn_mask.shape[1] > 1:
            attn_mask[:, 0] = False  # Mask out BOS token sink
        empty_rows = ~attn_mask.any(dim=1)
        if empty_rows.any():
            attn_mask[empty_rows, 0] = True  # Guard against all-False SDPA NaNs
        return projected, attn_mask

    def _get_i_clip(self, rest) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Override base class to encode instruction strings from batch.
        rest contains [instructions] from on_after_batch_transfer.
        """
        if not self.use_language:
            return None
        if not rest:
            return None
        instructions = rest[0]
        if instructions is None:
            return None
        return self.encode_language(instructions)

    def _process_conditions(
        self,
        conditions: Optional[torch.Tensor],
        noise_levels: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if conditions is None:
            return None
        return self.mlp_encoder(conditions)

    def training_step(self, batch, batch_idx, namespace="training"):
        """Training step with token-level instruction support."""
        xs, conditions, masks, gt_videos, *rest = batch
        i_clip = self._get_i_clip(rest)

        noise_levels, masks = self._get_training_noise_levels(xs, masks)
        xs_pred, loss = self.diffusion_model(
            xs,
            self._process_conditions(conditions),
            k=noise_levels,
            i_clip=i_clip,
        )
        loss = self._reweight_loss(loss, masks)

        if batch_idx % self.cfg.logging.loss_freq == 0:
            self.log(
                f"{namespace}/loss",
                loss,
                on_step=namespace == "training",
                on_epoch=namespace != "training",
                sync_dist=True,
            )

        xs, xs_pred = map(self._unnormalize_x, (xs, xs_pred))

        return {
            "loss": loss,
            "xs_pred": xs_pred,
            "xs": xs,
        }

    def _split_trainable_named_parameters(self):
        """
        Return (backbone_named_params, language_named_params) in a canonical order
        shared identically by configure_optimizers and _load_ema_weights_to_state_dict.
        """
        backbone_named = []
        language_named = []
        for k, p in self.diffusion_model.named_parameters():
            full_k = "diffusion_model." + k
            if self.use_language and (
                ".ca." in k or ".norm_ca." in k or k.endswith(".gamma_ca")
            ):
                language_named.append((full_k, p))
            else:
                backbone_named.append((full_k, p))
        for k, p in self.mlp_encoder.named_parameters():
            backbone_named.append(("mlp_encoder." + k, p))
        if self.use_language:
            for k, p in self.clip_projection.named_parameters():
                language_named.append(("clip_projection." + k, p))
        return backbone_named, language_named

    def configure_optimizers(self):
        backbone_named, language_named = self._split_trainable_named_parameters()
        if self.use_language and self.backbone_lr_scale != 1.0 and language_named:
            param_groups = [
                {
                    "params": [p for _, p in backbone_named],
                    "lr": self.cfg.lr * self.backbone_lr_scale,
                },
                {
                    "params": [p for _, p in language_named],
                    "lr": self.cfg.lr,
                },
            ]
        else:
            param_groups = [p for _, p in backbone_named] + [
                p for _, p in language_named
            ]

        optimizer_dynamics = torch.optim.AdamW(
            param_groups,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=self.cfg.optimizer_beta,
        )
        lr_scheduler_config = {
            "scheduler": get_scheduler(
                optimizer=optimizer_dynamics,
                **self.cfg.lr_scheduler,
            ),
            "interval": "step",
            "frequency": 1,
        }
        return {
            "optimizer": optimizer_dynamics,
            "lr_scheduler": lr_scheduler_config,
        }

    def _should_include_in_checkpoint(self, key: str) -> bool:
        if super()._should_include_in_checkpoint(key):
            return True
        if key.startswith("mlp_encoder."):
            return True
        if self.use_language and key.startswith("clip_projection."):
            return True
        return False

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        hp = checkpoint.setdefault("hyper_parameters", {})
        if isinstance(hp, dict):
            try:
                resolved_algo = OmegaConf.to_container(self.cfg, resolve=True)
            except Exception:
                resolved_algo = OmegaConf.to_container(self.cfg, resolve=False)
            hp["algorithm"] = resolved_algo

    def _load_ema_weights_to_state_dict(self, checkpoint: Dict[str, Any]) -> None:
        if (
            checkpoint.get("pretrained_ema", False)
            and len(checkpoint.get("optimizer_states", [])) == 0
        ):
            rank_zero_print(
                cyan("[EMA]"),
                "Checkpoint marked pretrained_ema=True with no optimizer_states; using state_dict weights.",
            )
            return
        ema_weights = checkpoint["optimizer_states"][0]["ema"]
        backbone_named, language_named = self._split_trainable_named_parameters()
        parameter_keys = [k for k, _ in backbone_named] + [
            k for k, _ in language_named
        ]
        assert len(parameter_keys) == len(ema_weights), (
            f"Number of original weights ({len(parameter_keys)}) and EMA weights "
            f"({len(ema_weights)}) do not match."
        )
        for key, weight in zip(parameter_keys, ema_weights):
            checkpoint["state_dict"][key] = weight
        rank_zero_print(
            cyan("[EMA]"),
            f"Loaded {len(ema_weights)} EMA weight tensors from checkpoint optimizer_states into state_dict.",
        )
