import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

wm_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(wm_root))

from pure_infer import LDiTPureInference


def quaternion_to_yaw(quats: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return torch.atan2(siny_cosp, cosy_cosp)


def compute_delta_actions(
    conditions_slice: torch.Tensor, action_frame: str = "ego"
) -> torch.Tensor:
    """
    Compute W-1 transitions [dx, dy, dyaw, dt] from W pose rows in float64
    without internal zero-padding (pure_infer.predict prepends the single zero-pad).
    """
    cond_f64 = torch.as_tensor(conditions_slice, dtype=torch.float64)
    if cond_f64.shape[0] <= 1:
        return torch.empty((0, 4), dtype=torch.float32)

    pos = cond_f64[:, :3]
    quats = cond_f64[:, 3:7]
    dx_world = pos[1:, 0] - pos[:-1, 0]
    dy_world = pos[1:, 1] - pos[:-1, 1]
    yaw = quaternion_to_yaw(quats)

    if action_frame == "ego":
        yaw_prev = yaw[:-1]
        cos_y = torch.cos(yaw_prev)
        sin_y = torch.sin(yaw_prev)
        dx = cos_y * dx_world + sin_y * dy_world
        dy = -sin_y * dx_world + cos_y * dy_world
    elif action_frame == "world":
        dx = dx_world
        dy = dy_world
    else:
        raise ValueError(f"Unsupported action_frame={action_frame!r}; expected 'ego' or 'world'.")

    dyaw_raw = yaw[1:] - yaw[:-1]
    dyaw = torch.atan2(torch.sin(dyaw_raw), torch.cos(dyaw_raw))
    dt = torch.full_like(dx, 0.1)
    return torch.stack([dx, dy, dyaw, dt], dim=-1).to(dtype=torch.float32)


def load_social_sample(
    data_dir: Path,
    split: str,
    sample_idx: int,
    action_frame: str = "ego",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    metadata_path = data_dir / "metadata" / f"{split}.pt"
    latent_dir = data_dir / "latents" / split
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=False)
    vm = {k: metadata[k][sample_idx] for k in metadata.keys()}
    scene = vm["scene"]
    traj_id = vm["trajectory_id"]
    conditions = vm["conditions"]
    instruction = vm.get("instruction", "") or ""
    latent_path = latent_dir / f"{scene}_{traj_id}_latent.pt"
    latents_all = torch.load(latent_path, map_location="cpu", weights_only=False)
    history_latents = latents_all[:4].unsqueeze(0)

    conds_5 = torch.as_tensor(conditions[:5], dtype=torch.float64)
    if conds_5.shape[0] < 5:
        raise ValueError(
            f"Sample {sample_idx} ({scene}_{traj_id}) has only {conds_5.shape[0]} conditions; need >= 5."
        )
    actions = compute_delta_actions(conds_5, action_frame=action_frame).unsqueeze(0)
    meta = {
        "scene": scene,
        "traj_id": traj_id,
        "instruction": str(instruction),
        "latents_all": latents_all,
        "conditions_all": torch.as_tensor(conditions, dtype=torch.float64),
    }
    return history_latents, actions, meta


def save_image_png(img: torch.Tensor, path: Path) -> None:
    try:
        from torchvision.utils import save_image

        if img.ndim == 4 and img.shape[0] == 1:
            img = img[0]
        save_image(img.clamp(0, 1), str(path))
    except Exception:
        from PIL import Image

        if img.ndim == 4 and img.shape[0] == 1:
            img = img[0]
        img = img.clamp(0, 1)
        img = (img * 255.0).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(img).save(str(path))


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    x = pred.clamp(0, 1).detach().cpu()
    y = gt.clamp(0, 1).detach().cpu()
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    if y.ndim == 4 and y.shape[0] == 1:
        y = y[0]
    mse = torch.mean((x - y) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    import math

    return float(20.0 * math.log10(1.0) - 10.0 * math.log10(mse))


def autoregressive_rollout(
    inferencer,
    history_latents: torch.Tensor,
    actions: torch.Tensor,
    meta: Dict[str, Any],
    device: str,
    output_dir: Path,
    horizon: int,
    force_sampling_steps: int,
    action_frame: str = "ego",
) -> Dict[str, Any]:
    try:
        if hasattr(inferencer.model, "sampling_timesteps"):
            inferencer.model.sampling_timesteps = force_sampling_steps
        if hasattr(inferencer.model, "diffusion_model") and hasattr(
            inferencer.model.diffusion_model, "sampling_timesteps"
        ):
            inferencer.model.diffusion_model.sampling_timesteps = force_sampling_steps
    except Exception:
        pass
    latents_all: torch.Tensor = meta["latents_all"]
    conditions_all: torch.Tensor = meta["conditions_all"]
    instruction: str = meta.get("instruction", "")
    i_clip = inferencer.encode_instructions([instruction], batch_size=1)

    hist = history_latents.clone().to(device)
    acts = actions.clone().to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_latent_dir = output_dir / "gt_latent"
    gt_rgb_dir = output_dir / "gt_rgb"
    pred_latent_dir = output_dir / "pred_latent"
    pred_rgb_dir = output_dir / "pred_rgb"
    metrics_txt = output_dir / "metrics.txt"
    gt_latent_dir.mkdir(exist_ok=True)
    gt_rgb_dir.mkdir(exist_ok=True)
    pred_latent_dir.mkdir(exist_ok=True)
    pred_rgb_dir.mkdir(exist_ok=True)
    T_total = latents_all.shape[0]
    with metrics_txt.open("w") as f:
        for k in range(1, horizon + 1):
            gt_index = 4 + k - 1
            gt_available = gt_index < T_total
            gt_latent_k = (
                latents_all[gt_index].unsqueeze(0).to(device) if gt_available else None
            )
            pred_latent, _ = inferencer.predict(
                hist, acts, return_rgb=False, i_clip=i_clip
            )

            pred_rgb = inferencer._decode_latents(pred_latent)

            torch.save(pred_latent.detach().cpu(), pred_latent_dir / f"step_{k:02d}.pt")
            if pred_rgb is not None:
                save_image_png(pred_rgb, pred_rgb_dir / f"step_{k:02d}.png")
            if gt_latent_k is not None:
                torch.save(gt_latent_k.detach().cpu(), gt_latent_dir / f"step_{k:02d}.pt")
                try:
                    gt_rgb = inferencer._decode_latents(gt_latent_k)
                    save_image_png(gt_rgb, gt_rgb_dir / f"step_{k:02d}.png")
                    if pred_rgb is not None:
                        psnr = compute_psnr(pred_rgb, gt_rgb)
                        f.write(f"step={k}, psnr={psnr:.3f}\n")
                except Exception as e:
                    print(f"Error decoding GT latent: {e}")

            hist = torch.cat([hist[:, 1:], pred_latent.unsqueeze(1)], dim=1)
            idx_cur = 4 + k
            idx_prev = idx_cur - 1
            if idx_cur < conditions_all.shape[0]:
                new_action = (
                    compute_delta_actions(
                        conditions_all[idx_prev : idx_cur + 1], action_frame=action_frame
                    )
                    .view(1, 1, 4)
                    .to(device=device, dtype=torch.float32)
                )
            else:
                new_action = torch.tensor(
                    [[[0.0, 0.0, 0.0, 0.1]]], device=device, dtype=torch.float32
                )
            acts = torch.cat([acts[:, 1:, :], new_action], dim=1)
    return {"saved_steps": horizon}


def find_valid_samples(
    data_dir: Path, split: str, min_frames: int, max_count: int
) -> List[int]:
    metadata_path = data_dir / "metadata" / f"{split}.pt"
    latent_dir = data_dir / "latents" / split
    md = torch.load(metadata_path, map_location="cpu", weights_only=False)
    total = len(md["scene"])
    res = []
    for idx in range(total):
        scene = md["scene"][idx]
        traj_id = md["trajectory_id"][idx]
        lp = latent_dir / f"{scene}_{traj_id}_latent.pt"
        if not lp.exists():
            continue
        try:
            lat = torch.load(lp, map_location="cpu", weights_only=False)
            conds = md["conditions"][idx] if "conditions" in md else None
            if (
                lat.shape[0] >= min_frames
                and conds is not None
                and len(conds) >= min_frames
            ):
                res.append(idx)
                if len(res) >= max_count:
                    break
        except Exception:
            continue
    return res


def gather_targets(
    data_dir: Path, targets: List[Tuple[str, str]], split: str
) -> List[int]:
    metadata_path = data_dir / "metadata" / f"{split}.pt"
    md = torch.load(metadata_path, map_location="cpu", weights_only=False)
    total = len(md["scene"])
    idxs = []
    for idx in range(total):
        s = md["scene"][idx]
        t = md["trajectory_id"][idx]
        for a, b in targets:
            if s == a and t == b:
                idxs.append(idx)
                break
    return idxs


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/lcvn")
    parser.add_argument(
        "--dfot-ckpt", type=str, default="../outputs/social_dit_xl_lang.ckpt"
    )
    parser.add_argument("--dfot-config", type=str, default=None)
    parser.add_argument("--vae-ckpt", type=str, default="../outputs/vae.ckpt")
    parser.add_argument("--out-dir", type=str, default="autoreg_vis")
    parser.add_argument("--split", type=str, default="validation_seen")
    parser.add_argument("--num-trajectories", type=int, default=3)
    parser.add_argument("--targets", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--force-sampling-steps", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=-1)
    parser.add_argument(
        "--action-frame", type=str, default=None, choices=["ego", "world"]
    )
    parser.add_argument("--no-ema", action="store_true", default=False)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir_root = Path(args.out_dir)
    device = args.device

    inferencer = LDiTPureInference(
        dfot_checkpoint_path=args.dfot_ckpt,
        vae_checkpoint_path=args.vae_ckpt,
        device=device,
        use_ema=not args.no_ema,
        dfot_config_path=args.dfot_config,
    )
    action_frame = args.action_frame or inferencer.action_frame

    if args.targets.strip():
        pairs = []
        for it in [x.strip() for x in args.targets.split(",") if x.strip()]:
            if ":" in it:
                s, t = it.split(":", 1)
                pairs.append((s, t))
        idxs = gather_targets(data_dir, pairs, args.split)
        if len(idxs) == 0:
            print("no targets matched")
            return
    else:
        min_frames = 5 if args.horizon == -1 else (4 + args.horizon)
        idxs = find_valid_samples(
            data_dir, args.split, min_frames, args.num_trajectories
        )

    for sample_idx in idxs[: args.num_trajectories]:
        hist, acts, meta = load_social_sample(
            data_dir, args.split, sample_idx, action_frame=action_frame
        )
        H = (
            args.horizon
            if args.horizon != -1
            else int(meta["latents_all"].shape[0]) - 4
        )
        if H <= 0:
            print(f"skip {sample_idx}: insufficient frames")
            continue
        hist = hist.to(device)
        acts = acts.to(device)
        out_dir = (
            out_dir_root
            / f"{args.split}_sample_{sample_idx:03d}_{meta['scene']}_{meta['traj_id']}"
        )
        autoregressive_rollout(
            inferencer,
            hist,
            acts,
            meta,
            device,
            out_dir,
            horizon=H,
            force_sampling_steps=args.force_sampling_steps,
            action_frame=action_frame,
        )
        print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
