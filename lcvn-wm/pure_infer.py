"""
Canonical DFoT 4-to-1 pure inference API for LCVN World Model.
Supports language-conditioned LDiT, 4-tier config resolution, EMA loading,
bfloat16 autocast, and lazy ImageVAE loading.
"""

import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

_wm_root = Path(__file__).resolve().parent
_repo_root = _wm_root.parent
if _wm_root.as_posix() not in sys.path:
    sys.path.insert(0, _wm_root.as_posix())

from algorithms import patch_flash_attn_interface

patch_flash_attn_interface()


def _get_rank() -> int:
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:
        pass
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID", "PMI_RANK"):
        val = os.environ.get(key)
        if val is not None:
            try:
                return int(val)
            except Exception:
                break
    return 0


def _log0(msg: str) -> None:
    verbose = str(os.environ.get("DFOT_VERBOSE", "1")).lower() in ("1", "true", "yes")
    if verbose and _get_rank() == 0:
        print(msg, flush=True)


def _strip_state_dict_key(k: str) -> str:
    """Repeatedly strip wrapper prefixes (module., algorithm., _orig_mod.)."""
    nk = k
    changed = True
    while changed:
        changed = False
        for prefix in ("module.", "algorithm.", "_orig_mod."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
                changed = True
    if nk.startswith("diffusion_model._orig_mod."):
        nk = nk.replace("diffusion_model._orig_mod.", "diffusion_model.", 1)
    elif ".diffusion_model._orig_mod." in nk:
        nk = nk.replace(".diffusion_model._orig_mod.", ".diffusion_model.")
    return nk


def _infer_language_cfg_from_state_dict(
    state_dict: Dict[str, torch.Tensor]
) -> Dict[str, object]:
    """Infer language-conditioning fields from checkpoint state_dict keys/shapes."""
    clip_proj_shape = None
    ca_layers = set()
    has_gamma_ca = False
    layer_pattern = re.compile(r"\.blocks\.(\d+)\.ca\.(?:q|to_q)\.weight$")

    for k, v in state_dict.items():
        nk = _strip_state_dict_key(k)
        if (
            nk in ("clip_projection.weight", "clip_projection.0.weight")
            and hasattr(v, "shape")
            and len(v.shape) == 2
        ):
            clip_proj_shape = tuple(v.shape)
        if nk.endswith(".gamma_ca"):
            has_gamma_ca = True
        m = layer_pattern.search(nk)
        if m:
            ca_layers.add(int(m.group(1)))

    use_language = len(ca_layers) > 0 or clip_proj_shape is not None
    clip_model = "openai/clip-vit-large-patch14"
    if clip_proj_shape is not None and clip_proj_shape[1] == 512:
        clip_model = "openai/clip-vit-base-patch32"

    return {
        "use_language": use_language,
        "language_layers": sorted(ca_layers),
        "clip_model": clip_model,
        "has_gamma_ca": has_gamma_ca,
    }


class LDiTPureInference:
    """DFoT 4-to-1 pure inference API with EMA, sampling_timesteps, i_clip, and lazy VAE."""

    def __init__(
        self,
        dfot_checkpoint_path: str,
        vae_checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        override_denoise_steps: Optional[int] = None,
        use_ema: bool = True,
        dfot_config_path: Optional[str] = None,
    ):
        self.device = device
        self.use_ema = use_ema
        self.vae_checkpoint_path = vae_checkpoint_path
        self.vae = None
        self._denoise_steps = (
            int(override_denoise_steps) if override_denoise_steps is not None else None
        )
        self.dfot_config_path = dfot_config_path
        self.model, self.cfg = self._load_dfot_model(
            dfot_checkpoint_path,
            override_denoise_steps=self._denoise_steps,
            use_ema=use_ema,
            dfot_config_path=dfot_config_path,
        )
        self.action_frame = str(
            getattr(self.model, "action_frame", None)
            or getattr(self.cfg, "action_frame", None)
            or "ego"
        )
        _log0(f"LDiT 4-to-1 Inferencer ready (action_frame={self.action_frame}).")

    def _resolve_algo_cfg(
        self,
        checkpoint_path: str,
        checkpoint: dict,
        dfot_config_path: Optional[str] = None,
    ):
        os.environ.setdefault("PWD", str(_wm_root))

        # 1. Explicit config path or environment override
        cfg_candidate = (
            dfot_config_path
            or os.environ.get("DFOT_CONFIG_PATH")
            or os.environ.get("DFOT_CFG")
        )
        if cfg_candidate:
            cand_path = Path(cfg_candidate)
            if not cand_path.is_absolute():
                for base in (Path.cwd(), _wm_root, _repo_root / "lcvn-ac"):
                    probe = (base / cand_path).resolve()
                    if probe.exists():
                        cand_path = probe
                        break
                else:
                    cand_path = (_wm_root / cand_path).resolve()
            if not cand_path.exists():
                raise FileNotFoundError(
                    f"Explicit dfot_config_path not found: {cfg_candidate} -> {cand_path}"
                )
            full_cfg = OmegaConf.load(cand_path)
            algo_node = getattr(full_cfg, "algorithm", full_cfg)
            _log0(f"Hydra config resolved (explicit): {cand_path}")
            return OmegaConf.create(OmegaConf.to_container(algo_node, resolve=True))

        # 2. Search upward from checkpoint for .hydra/config.yaml
        ckpt_path = Path(checkpoint_path).resolve()
        current = ckpt_path.parent
        for _ in range(5):
            candidate = current / ".hydra" / "config.yaml"
            if candidate.exists():
                full_cfg = OmegaConf.load(candidate)
                algo_node = getattr(full_cfg, "algorithm", full_cfg)
                _log0(f"Hydra config resolved (ckpt ancestor): {candidate}")
                return OmegaConf.create(OmegaConf.to_container(algo_node, resolve=True))
            if current.parent == current:
                break
            current = current.parent

        # 3. Embedded hyper_parameters in checkpoint
        hp = checkpoint.get("hyper_parameters", {}) if isinstance(checkpoint, dict) else {}
        if isinstance(hp, dict) and hp.get("algorithm", None) is not None:
            _log0("Hydra config resolved from checkpoint hyper_parameters.")
            algo_node = OmegaConf.create(hp["algorithm"])
            try:
                return OmegaConf.create(OmegaConf.to_container(algo_node, resolve=True))
            except Exception:
                return algo_node

        # 4. Compose defaults via Hydra and infer language flags from checkpoint state_dict
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()

        config_dir = _wm_root / "configurations"
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            full_cfg = compose(
                config_name="config",
                overrides=[
                    "dataset=lcvn",
                    "algorithm=ldit_video_social",
                    "experiment=video_generation",
                ],
            )
            algo_cfg = OmegaConf.create(
                OmegaConf.to_container(full_cfg.algorithm, resolve=True)
            )

        sd = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        inferred = _infer_language_cfg_from_state_dict(sd)
        with open_dict(algo_cfg):
            algo_cfg.use_language = bool(inferred["use_language"])
            if inferred["use_language"]:
                algo_cfg.language_layers = list(inferred["language_layers"])
                algo_cfg.clip_model = str(inferred["clip_model"])

        _log0(
            f"Hydra config composed from defaults ({config_dir}); "
            f"inferred use_language={algo_cfg.use_language}, "
            f"layers={getattr(algo_cfg, 'language_layers', None)}"
        )
        return algo_cfg

    def _load_dfot_model(
        self,
        checkpoint_path: str,
        override_denoise_steps: Optional[int] = None,
        use_ema: bool = True,
        dfot_config_path: Optional[str] = None,
    ):
        _log0(f"Loading DFoT model weights: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        algo_cfg = self._resolve_algo_cfg(
            checkpoint_path, checkpoint, dfot_config_path=dfot_config_path
        )

        with open_dict(algo_cfg):
            algo_cfg.compile = False
            if "init_weights_from" in algo_cfg:
                algo_cfg.init_weights_from = None
            if "tasks" in algo_cfg:
                if "prediction" in algo_cfg.tasks:
                    algo_cfg.tasks.prediction.enabled = False
                if "interpolation" in algo_cfg.tasks:
                    algo_cfg.tasks.interpolation.enabled = False
            if override_denoise_steps is not None:
                algo_cfg.diffusion.sampling_timesteps = int(override_denoise_steps)

        from algorithms.ldit.ldit_video_social import LDiTVideoSocial

        model = LDiTVideoSocial(algo_cfg)

        raw_sd = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        normalized_sd = {_strip_state_dict_key(k): v for k, v in raw_sd.items()}

        if (
            use_ema
            and isinstance(checkpoint, dict)
            and checkpoint.get("optimizer_states")
            and isinstance(checkpoint["optimizer_states"][0], dict)
            and checkpoint["optimizer_states"][0].get("ema")
        ):
            ckpt_for_ema = {
                "state_dict": normalized_sd,
                "optimizer_states": checkpoint["optimizer_states"],
                "pretrained_ema": checkpoint.get("pretrained_ema", False),
            }
            model._load_ema_weights_to_state_dict(ckpt_for_ema)
            _log0("Loaded EMA weights from checkpoint optimizer_states.")

        missing, unexpected = model.load_state_dict(normalized_sd, strict=False)
        missing_required = [k for k in missing if model._should_include_in_checkpoint(k)]
        if missing_required or unexpected:
            raise RuntimeError(
                f"Checkpoint weight mismatch for {checkpoint_path}: "
                f"missing_required={missing_required[:10]} (total {len(missing_required)}), "
                f"unexpected={unexpected[:10]} (total {len(unexpected)})"
            )

        _log0(
            f"DFoT weights aligned ({len(normalized_sd)} tensors); "
            f"sampling_timesteps={getattr(getattr(model, 'diffusion_model', None), 'sampling_timesteps', None)}, "
            f"use_language={getattr(model, 'use_language', False)}"
        )
        model.eval().to(self.device)
        return model, algo_cfg

    def _load_vae(self, vae_checkpoint_path: str):
        _log0(f"Loading ImageVAE decoder: {vae_checkpoint_path}")
        from algorithms.vae.image_vae.trainer import ImageVAE

        vae = ImageVAE._from_pretrained_custom(vae_checkpoint_path)
        return vae.eval().to(self.device)

    def _ensure_vae(self):
        if self.vae is None:
            if not self.vae_checkpoint_path:
                raise ValueError(
                    "vae_checkpoint_path is required when return_rgb=True or _decode_latents is called."
                )
            self.vae = self._load_vae(self.vae_checkpoint_path)
        return self.vae

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        vae = self._ensure_vae()
        vae_param = next(vae.parameters())
        z = latents.to(device=vae_param.device, dtype=vae_param.dtype)
        if z.ndim == 5:
            b, t, c, h, w = z.shape
            decoded = vae.decode(z.reshape(b * t, c, h, w))
            decoded = decoded.reshape(b, t, *decoded.shape[1:])
        else:
            decoded = vae.decode(z)
        return torch.clamp((decoded + 1.0) / 2.0, 0.0, 1.0)

    @torch.no_grad()
    def encode_instructions(
        self,
        instructions: Optional[Sequence[Optional[str]]],
        batch_size: int,
    ):
        if not getattr(self.model, "use_language", False):
            return None
        if instructions is None:
            norm_inst = [""] * batch_size
        else:
            norm_inst = [s if isinstance(s, str) else "" for s in list(instructions)]
            if len(norm_inst) < batch_size:
                norm_inst.extend([""] * (batch_size - len(norm_inst)))
            elif len(norm_inst) > batch_size:
                norm_inst = norm_inst[:batch_size]
        return self.model.encode_language(norm_inst)

    @torch.no_grad()
    def _predict_next_latent(
        self,
        latents_input: torch.Tensor,
        actions_input: torch.Tensor,
        instructions: Optional[Sequence[Optional[str]]] = None,
        i_clip=None,
    ) -> torch.Tensor:
        b, t = latents_input.shape[:2]
        latents_norm = self.model._normalize_x(latents_input)
        zero_pad = torch.zeros(
            b, 1, actions_input.shape[-1], device=self.device, dtype=actions_input.dtype
        )
        actions_padded = torch.cat([zero_pad, actions_input], dim=1)

        if i_clip is None:
            i_clip = self.encode_instructions(instructions, b)

        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available()
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_seq = self.model._predict_sequence(
                    context=latents_norm,
                    length=t + 1,
                    conditions=actions_padded,
                    i_clip=i_clip,
                )[0]
            pred_seq = pred_seq.float()
        else:
            pred_seq = self.model._predict_sequence(
                context=latents_norm,
                length=t + 1,
                conditions=actions_padded,
                i_clip=i_clip,
            )[0]
        return self.model._unnormalize_x(pred_seq[:, -1])

    @torch.no_grad()
    def predict(
        self,
        history_latents: torch.Tensor,
        actions: torch.Tensor,
        return_rgb: bool = True,
        instructions: Optional[Sequence[Optional[str]]] = None,
        i_clip=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert history_latents.ndim == 5, (
            f"history_latents must be 5D, got {history_latents.shape}"
        )
        assert history_latents.shape[1] == 4, (
            f"need 4 historical frames, got {history_latents.shape[1]}"
        )
        assert actions.ndim == 3 and actions.shape[1:] == (4, 4), (
            f"actions must be (B, 4, 4), got {actions.shape}"
        )

        history_latents = history_latents.to(device=self.device, dtype=torch.float32)
        actions = actions.to(device=self.device, dtype=torch.float32)

        pred_latent = self._predict_next_latent(
            history_latents, actions, instructions=instructions, i_clip=i_clip
        )
        rgb = self._decode_latents(pred_latent) if return_rgb else None
        return pred_latent, rgb

    def predict_from_numpy(
        self,
        history_latents: np.ndarray,
        actions: np.ndarray,
        return_rgb: bool = True,
        instructions: Optional[Sequence[Optional[str]]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        pred_latent, rgb_image = self.predict(
            torch.from_numpy(history_latents).float(),
            torch.from_numpy(actions).float(),
            return_rgb=return_rgb,
            instructions=instructions,
        )
        return pred_latent.cpu().numpy(), (
            rgb_image.cpu().numpy() if rgb_image is not None else None
        )


def create_inferencer(
    dfot_checkpoint_path: Optional[str] = None,
    vae_checkpoint_path: Optional[str] = None,
    device: str = "cuda",
    denoise_steps: Optional[int] = None,
    dfot_config_path: Optional[str] = None,
    use_ema: bool = True,
) -> LDiTPureInference:
    env_dfot = os.environ.get("DFOT_WEIGHTS_PT") or os.environ.get("DFOT_CKPT")
    env_vae = os.environ.get("DFOT_VAE_CKPT")
    env_cfg = os.environ.get("DFOT_CONFIG_PATH") or os.environ.get("DFOT_CFG")

    dfot_ckpt = dfot_checkpoint_path or env_dfot
    vae_ckpt = vae_checkpoint_path or env_vae
    cfg_path = dfot_config_path or env_cfg

    if not dfot_ckpt:
        raise ValueError(
            "DFoT weights path not provided (DFOT_WEIGHTS_PT / DFOT_CKPT / dfot_checkpoint_path)."
        )

    return LDiTPureInference(
        dfot_checkpoint_path=dfot_ckpt,
        vae_checkpoint_path=vae_ckpt,
        device=device,
        override_denoise_steps=denoise_steps,
        use_ema=use_ema,
        dfot_config_path=cfg_path,
    )
