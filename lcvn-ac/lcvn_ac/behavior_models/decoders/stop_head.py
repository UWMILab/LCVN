import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class StopHead(nn.Module):
    """Decoupled residual latent-space stopping and trajectory-progress predictor."""

    def __init__(
        self,
        lang_dim: int = 768,
        feature_dim: int = 64,
        geom_dim: int = 5,
        step_dropout_p: float = 0.25,
        vis_dropout_p: float = 0.35,
        head_dropout_p: float = 0.3,
        lang_dropout_p: float = 0.2,
        label_smoothing: float = 0.05,
        use_step_feature: bool = True,
        pos_weight: float = 2.0,
        prog_loss_weight: float = 0.25,
        max_steps: float = 64.0,
        init_stop_bias: float = -1.45,
    ) -> None:
        super().__init__()
        self.lang_dim = int(lang_dim)
        self.feature_dim = int(feature_dim)
        self.geom_dim = int(geom_dim)
        self.step_dropout_p = float(step_dropout_p)
        self.vis_dropout_p = float(vis_dropout_p)
        self.head_dropout_p = float(head_dropout_p)
        self.lang_dropout_p = float(lang_dropout_p)
        self.label_smoothing = float(label_smoothing)
        assert 0.0 <= self.label_smoothing < 0.5, (
            f"label_smoothing must be in [0.0, 0.5), got {self.label_smoothing}"
        )
        self.use_step_feature = bool(use_step_feature)
        self.pos_weight = float(pos_weight)  # accepted for backward compat; unused by balanced BCE
        self.prog_loss_weight = float(prog_loss_weight)
        self.log_step_denom = math.log1p(float(max_steps))

        self.visual_encoder = nn.Sequential(
            nn.Conv2d(4, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.AvgPool2d(kernel_size=4, stride=4),
            nn.Flatten(start_dim=1),
            nn.Linear(64, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
        )

        self.lang_proj = nn.Sequential(
            nn.Dropout(self.lang_dropout_p),
            nn.Linear(self.lang_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.SiLU(),
        )

        self.gs_proj = nn.Sequential(
            nn.Linear(self.geom_dim + 1, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.SiLU(),
        )

        self.base_mlp = nn.Sequential(
            nn.Linear(2 * self.feature_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(self.head_dropout_p),
            nn.Linear(128, 2),
        )

        self.vis_mlp = nn.Sequential(
            nn.Dropout(self.head_dropout_p),
            nn.Linear(5 * self.feature_dim + 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(self.head_dropout_p),
            nn.Linear(128, 2),
        )

        with torch.no_grad():
            self.base_mlp[-1].bias.zero_()
            self.base_mlp[-1].bias[0] = float(init_stop_bias)
            self.vis_mlp[-1].weight.mul_(0.1)
            self.vis_mlp[-1].bias.zero_()

    def encode_visual(self, latents: Tensor) -> Tensor:
        return self.visual_encoder(latents)

    def encode_lang(self, lang_emb: Tensor) -> Tensor:
        return self.lang_proj(lang_emb)

    @staticmethod
    def _augment_latents(latents: Tensor) -> Tensor:
        """Apply WM-proxy corruptions (gain, 3x3 blur blend, Gaussian noise) to (N, 4, H, W)."""
        n = latents.shape[0]
        if n == 0:
            return latents
        device = latents.device
        dtype = latents.dtype

        gain = 1.0 + (torch.rand(n, 1, 1, 1, device=device, dtype=dtype) * 0.2 - 0.1)
        aug = latents * gain

        blurred = F.avg_pool2d(aug, kernel_size=3, stride=1, padding=1)
        do_blur = (torch.rand(n, 1, 1, 1, device=device, dtype=dtype) < 0.3)
        alpha = torch.rand(n, 1, 1, 1, device=device, dtype=dtype) * 0.4 * do_blur
        aug = (1.0 - alpha) * aug + alpha * blurred

        noise_std = torch.rand(n, 1, 1, 1, device=device, dtype=dtype) * 0.15
        aug = aug + torch.randn_like(aug) * noise_std
        return aug

    def _forward_from_features(
        self,
        v_t: Tensor,
        v_0: Tensor,
        g_lang: Tensor,
        geom_t: Tensor,
        step_t: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        log_step = (torch.log1p(step_t.float().clamp(min=0.0)) / self.log_step_denom).unsqueeze(-1)
        if not self.use_step_feature:
            log_step = torch.zeros_like(log_step)
        elif self.training and self.step_dropout_p > 0.0:
            keep_s = (
                torch.rand(log_step.shape, device=log_step.device, dtype=torch.float32) >= self.step_dropout_p
            ).to(log_step.dtype)
            log_step = log_step * keep_s
        log_step = log_step.to(dtype=v_t.dtype)

        gs = self.gs_proj(torch.cat([geom_t.to(dtype=v_t.dtype), log_step], dim=-1))
        base_in = torch.cat([g_lang, gs], dim=-1)
        base_out = self.base_mlp(base_in)

        diff = v_t - v_0
        cos = F.cosine_similarity(v_t.float(), v_0.float(), dim=-1, eps=1e-6).unsqueeze(-1).to(dtype=v_t.dtype)
        l2 = (
            torch.sqrt(diff.float().pow(2).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(v_t.shape[-1])
        ).to(dtype=v_t.dtype)
        vis_in = torch.cat([v_t, v_0, diff, cos, l2, base_in], dim=-1)
        vis_delta = self.vis_mlp(vis_in)
        if self.training and self.vis_dropout_p > 0.0:
            keep_v = (
                torch.rand(v_t.shape[:-1] + (1,), device=v_t.device, dtype=torch.float32) >= self.vis_dropout_p
            ).to(dtype=vis_delta.dtype)
            vis_delta = vis_delta * keep_v + 0.0 * vis_delta

        out = base_out + vis_delta
        return out[..., 0], out[..., 1]

    def forward(
        self,
        vae_latent_t: Tensor,
        vae_latent_0: Optional[Tensor],
        lang_emb: Optional[Tensor],
        geom_t: Tensor,
        step_t: Tensor,
        v_0_cached: Optional[Tensor] = None,
        g_lang_cached: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict (stop_logit, prog_logit) for (B, 4, 32, 32) or (T, B, 4, 32, 32) inputs."""
        is_seq = vae_latent_t.ndim == 5
        if is_seq:
            t_len, b_sz = vae_latent_t.shape[:2]
            v_t = self.encode_visual(vae_latent_t.reshape(t_len * b_sz, *vae_latent_t.shape[2:])).reshape(
                t_len, b_sz, self.feature_dim
            )
            if v_0_cached is None:
                assert vae_latent_0 is not None
                v_0 = self.encode_visual(vae_latent_0)
            else:
                v_0 = v_0_cached
            if v_0.ndim == 2:
                v_0 = v_0.unsqueeze(0).expand(t_len, b_sz, self.feature_dim)

            if g_lang_cached is None:
                assert lang_emb is not None
                g_lang = self.encode_lang(lang_emb)
            else:
                g_lang = g_lang_cached
            if g_lang.ndim == 2:
                g_lang = g_lang.unsqueeze(0).expand(t_len, b_sz, self.feature_dim)
        else:
            v_t = self.encode_visual(vae_latent_t)
            if v_0_cached is None:
                assert vae_latent_0 is not None
                v_0 = self.encode_visual(vae_latent_0)
            else:
                v_0 = v_0_cached
            if g_lang_cached is None:
                assert lang_emb is not None
                g_lang = self.encode_lang(lang_emb)
            else:
                g_lang = g_lang_cached

        return self._forward_from_features(v_t, v_0, g_lang, geom_t, step_t)

    def compute_loss(
        self,
        vae_latent: Tensor,
        ep_start_vae_latent: Tensor,
        ep_terminal_vae_latent: Tensor,
        lang_emb: Tensor,
        geom_feats: Tensor,
        ep_terminal_geom: Tensor,
        ep_step: Tensor,
        ep_len: Tensor,
        valid_mask: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        t_len, b_sz = vae_latent.shape[:2]

        start_lat = self._augment_latents(ep_start_vae_latent) if self.training else ep_start_vae_latent
        if self.training:
            aug_win = self._augment_latents(
                vae_latent.reshape(t_len * b_sz, *vae_latent.shape[2:])
            ).reshape_as(vae_latent)
            is_s0_win = valid_mask & (ep_step == 0)
            win_lat_tb = torch.where(
                is_s0_win[:, :, None, None, None],
                start_lat.unsqueeze(0).expand_as(vae_latent),
                aug_win,
            )
            term_lat = torch.where(
                (ep_len <= 1)[:, None, None, None],
                start_lat,
                self._augment_latents(ep_terminal_vae_latent),
            )
        else:
            win_lat_tb = vae_latent
            term_lat = ep_terminal_vae_latent

        v_0 = self.encode_visual(start_lat)
        g_lang = self.encode_lang(lang_emb)

        v_win = self.encode_visual(win_lat_tb.reshape(t_len * b_sz, *vae_latent.shape[2:])).reshape(
            t_len, b_sz, self.feature_dim
        )
        v_0_win = v_0.unsqueeze(0).expand(t_len, b_sz, self.feature_dim)
        g_lang_win = g_lang.unsqueeze(0).expand(t_len, b_sz, self.feature_dim)
        stop_logit_win, prog_logit_win = self._forward_from_features(
            v_win, v_0_win, g_lang_win, geom_feats, ep_step
        )

        v_term = self.encode_visual(term_lat)
        term_step = (ep_len - 1).clamp(min=0)
        stop_logit_term, prog_logit_term = self._forward_from_features(
            v_term, v_0, g_lang, ep_terminal_geom, term_step
        )

        # Deliberately ignore ambiguous T-2 frames: negatives only where ep_step <= ep_len - 3
        neg_mask = valid_mask & (ep_step <= (ep_len.unsqueeze(0) - 3))
        pos_logits = stop_logit_term.float()
        neg_logits = stop_logit_win[neg_mask].float()

        eps = self.label_smoothing
        loss_pos = F.binary_cross_entropy_with_logits(
            pos_logits, torch.full_like(pos_logits, 1.0 - eps, dtype=torch.float32)
        )
        if neg_logits.numel() > 0:
            loss_neg = F.binary_cross_entropy_with_logits(
                neg_logits, torch.full_like(neg_logits, eps, dtype=torch.float32)
            )
            bce_loss = 0.5 * (loss_pos + loss_neg)
        else:
            bce_loss = loss_pos + 0.0 * stop_logit_win.float().sum()

        prog_term_pred = torch.sigmoid(prog_logit_term.float())
        prog_term_loss = F.smooth_l1_loss(prog_term_pred, torch.ones_like(prog_term_pred))
        denom = (ep_len - 1).clamp(min=1).float().unsqueeze(0)
        prog_target = (ep_step.float() / denom).clamp(0.0, 1.0)
        prog_win_pred = torch.sigmoid(prog_logit_win.float())
        if valid_mask.any():
            prog_win_loss = F.smooth_l1_loss(prog_win_pred[valid_mask], prog_target[valid_mask])
            prog_loss = 0.5 * (prog_win_loss + prog_term_loss)
        else:
            prog_loss = prog_term_loss + 0.0 * prog_win_pred.sum()

        total_loss = bce_loss + self.prog_loss_weight * prog_loss

        with torch.no_grad():
            prob_pos = torch.sigmoid(pos_logits).mean()
            prob_neg = (
                torch.sigmoid(neg_logits).mean()
                if neg_logits.numel() > 0
                else torch.zeros((), device=pos_logits.device, dtype=torch.float32)
            )
        metrics = {
            "loss_stop_bce": bce_loss.detach(),
            "loss_stop_prog": prog_loss.detach(),
            "stop_prob_gt_pos": prob_pos,
            "stop_prob_gt_neg": prob_neg,
        }
        return total_loss, metrics
