import argparse
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTokenizer


DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"


def _extract_latents_f32(latents_obj) -> np.ndarray:
    if isinstance(latents_obj, torch.Tensor):
        return latents_obj.detach().float().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(latents_obj, dtype=np.float32)


def _finalize_memmap(tmp_path: Path, final_path: Path, valid_count: int, expected_count: int) -> None:
    if valid_count == expected_count:
        os.replace(tmp_path, final_path)
        return
    arr = np.load(tmp_path, mmap_mode="r")
    out = np.lib.format.open_memmap(final_path, mode="w+", dtype=arr.dtype, shape=(valid_count, *arr.shape[1:]))
    chunk = 8192
    for s in range(0, valid_count, chunk):
        e = min(s + chunk, valid_count)
        out[s:e] = arr[s:e]
    out.flush()
    del out, arr
    tmp_path.unlink()


def _force_symlink(target: Path, link_path: Path) -> None:
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(str(target.resolve()), str(link_path))


def _resolve_traj_path(raw_traj_path, dataset_root: Path) -> Optional[Path]:
    if raw_traj_path is None:
        return None
    raw_str = str(raw_traj_path).replace("\\", "/")
    p = Path(raw_str)
    if p.exists():
        return p
    if not p.is_absolute():
        ac_root = Path(__file__).resolve().parents[1]
        repo_root = ac_root.parent
        for base in (
            dataset_root,
            dataset_root.parent,
            dataset_root.parent.parent,
            repo_root / "lcvn-wm",
            repo_root,
        ):
            cand = (base / p).resolve()
            if cand.exists():
                return cand
    return p


def _format_instruction(raw_instr, lang_action=None) -> str:
    instr = raw_instr if isinstance(raw_instr, str) else ""
    if not instr and lang_action is not None:
        actions_flat = lang_action.flatten().tolist()
        deduped = []
        prev = None
        for a in actions_flat:
            if a != prev:
                deduped.append(a)
                prev = a
        instr = ", ".join(str(a) for a in deduped)
    return instr


def _encode_clip_texts(
    texts: list[str],
    clip_model_id: str,
    clip_batch_size: int,
    expected_lang_dim: Optional[int] = None,
) -> tuple[np.ndarray, int]:
    """Encode all instructions (including empty strings '') via CLIPTextModel .pooler_output."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_id)
    clip_model = CLIPTextModel.from_pretrained(clip_model_id, use_safetensors=True).to(device).eval()

    inferred_dim = int(clip_model.config.hidden_size)
    if expected_lang_dim is not None and int(expected_lang_dim) != inferred_dim:
        raise ValueError(
            f"Requested lang_dim={expected_lang_dim} mismatches {clip_model_id} hidden_size={inferred_dim}"
        )

    num_eps = len(texts)
    norm_texts = [s if isinstance(s, str) else "" for s in texts]
    lang_emb_arr = np.zeros((num_eps, inferred_dim), dtype=np.float32)

    for start in range(0, num_eps, clip_batch_size):
        batch_texts = norm_texts[start : start + clip_batch_size]
        tokens = clip_tokenizer(
            batch_texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            emb = clip_model(**tokens).pooler_output.float().cpu().numpy()
        lang_emb_arr[start : start + len(batch_texts)] = emb

    return lang_emb_arr, inferred_dim


def _compute_actions_and_yaw(
    delta: np.ndarray, yaw_raw: np.ndarray, T: int, action_frame: str
) -> tuple[np.ndarray, np.ndarray]:
    yaw_arr = np.asarray(yaw_raw, dtype=np.float64)[:T]
    yaw_wrapped = np.arctan2(np.sin(yaw_arr), np.cos(yaw_arr)).astype(np.float32).reshape(T, 1)

    actions = np.zeros((T, 4), dtype=np.float32)
    if T > 1:
        dyaw = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2])).astype(np.float32)
        if action_frame == "ego":
            y_step = yaw_arr[: T - 1]
            c = np.cos(y_step)
            s = np.sin(y_step)
            dx = (c * delta[:, 0] + s * delta[:, 1]).astype(np.float32)
            dy = (-s * delta[:, 0] + c * delta[:, 1]).astype(np.float32)
        elif action_frame == "world":
            dx = delta[:, 0].astype(np.float32)
            dy = delta[:, 1].astype(np.float32)
        else:
            raise ValueError(f"Unsupported action_frame: {action_frame}")
        actions[:-1, 0] = dx
        actions[:-1, 1] = dy
        actions[:-1, 2] = dyaw
        actions[:-1, 3] = 0.1
    return actions, yaw_wrapped


def build_cache(
    dataset_root: Path,
    split: str,
    lang_dim: Optional[int] = None,
    output_root: Path = Path("data/social_cached"),
    fmt: str = "flat",
    clip_batch_size: int = 256,
    action_frame: str = "ego",
    reuse_from: Optional[Path] = None,
    clip_model_id: str = DEFAULT_CLIP_MODEL,
    reuse_actions: bool = False,
) -> None:
    """
    Build LCVN-AC split cache from metadata/{split}.pt, latents/{split}, and traj_data.pkl:
    - Converts bfloat16 latents to float32 safely
    - Wraps yaw and dyaw via atan2(sin, cos) to [-pi, pi]
    - Computes Track 1 SE(2) ego-frame [dx_ego, dy_ego, dyaw, dt] (or world-frame) actions
    - Encodes all instructions (including empty strings '') via CLIP-L/14 .pooler_output (768D)
    - In --reuse-from: validates existing auto_lang_ann.npy dim == lang_dim; rebuilds it on mismatch
    """
    meta_path = dataset_root / f"metadata/{split}.pt"
    latent_dir = dataset_root / f"latents/{split}"

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    if reuse_from is None and not latent_dir.exists():
        raise FileNotFoundError(f"Latent directory not found: {latent_dir}")

    out_split_dir = output_root / split
    out_split_dir.mkdir(parents=True, exist_ok=True)

    metadata = torch.load(meta_path, map_location="cpu", weights_only=False)
    scenes = metadata["scene"]
    tids = metadata["trajectory_id"]
    frames = metadata["num_frames"]
    instrs = metadata.get("instruction", [None] * len(scenes))
    traj_paths = metadata.get("traj_path", [None] * len(scenes))

    N = len(scenes)
    total_frames_upper = int(sum(int(t) for t in frames))

    if reuse_from is not None:
        if fmt != "flat":
            raise ValueError("--reuse-from only supports --format flat")
        reuse_split_dir = Path(reuse_from) / split
        reuse_flat_dir = reuse_split_dir / "cached_feats_flat"
        for req in [
            reuse_split_dir / "ep_start_end_ids.npy",
            reuse_split_dir / "auto_lang_ann.npy",
            reuse_flat_dir / "vae_latents.npy",
            reuse_flat_dir / "reset.npy",
            reuse_flat_dir / "discrete_action.npy",
        ]:
            if not req.exists():
                raise FileNotFoundError(f"Missing required --reuse-from asset: {req}")

        ep_bounds_ref = np.load(reuse_split_dir / "ep_start_end_ids.npy")
        if len(ep_bounds_ref) != N:
            raise ValueError(f"[{split}] Episode count mismatch: metadata={N} vs reuse={len(ep_bounds_ref)}")
        meta_lens = np.array([int(t) for t in frames], dtype=np.int64)
        ref_lens = (ep_bounds_ref[:, 1] - ep_bounds_ref[:, 0]).astype(np.int64)
        if not np.array_equal(meta_lens, ref_lens):
            raise ValueError(f"[{split}] Frame length mismatch between metadata and --reuse-from cache")
        if int(ep_bounds_ref[-1, 1]) != total_frames_upper:
            raise ValueError(f"[{split}] Total frame mismatch: {ep_bounds_ref[-1, 1]} vs {total_frames_upper}")

        flat_dir = out_split_dir / "cached_feats_flat"
        flat_dir.mkdir(parents=True, exist_ok=True)
        _force_symlink(reuse_split_dir / "ep_start_end_ids.npy", out_split_dir / "ep_start_end_ids.npy")
        _force_symlink(reuse_flat_dir / "vae_latents.npy", flat_dir / "vae_latents.npy")
        _force_symlink(reuse_flat_dir / "reset.npy", flat_dir / "reset.npy")
        _force_symlink(reuse_flat_dir / "discrete_action.npy", flat_dir / "discrete_action.npy")

        reuse_lang_path = reuse_split_dir / "auto_lang_ann.npy"
        reuse_lang_data = np.load(reuse_lang_path, allow_pickle=True).item()
        reuse_emb = np.asarray(reuse_lang_data.get("language", {}).get("emb"))
        reuse_raw = reuse_lang_data.get("language", {}).get("raw", reuse_lang_data.get("language", {}).get("ann"))

        expected_dim = int(lang_dim) if lang_dim is not None else (
            768 if clip_model_id == DEFAULT_CLIP_MODEL else None
        )

        can_symlink_actions = (
            reuse_actions
            and (reuse_flat_dir / "rel_actions.npy").is_file()
            and (reuse_flat_dir / "yaw.npy").is_file()
        )

        lang_raw_rebuilt: list[str] = []
        if can_symlink_actions:
            _force_symlink(reuse_flat_dir / "rel_actions.npy", flat_dir / "rel_actions.npy")
            _force_symlink(reuse_flat_dir / "yaw.npy", flat_dir / "yaw.npy")
            for i in range(N):
                raw_i = instrs[i] if isinstance(instrs[i], str) else ""
                if not raw_i and reuse_raw is not None and i < len(reuse_raw) and isinstance(reuse_raw[i], str):
                    raw_i = reuse_raw[i]
                lang_raw_rebuilt.append(raw_i)
            print(f"[{split}] Symlinked latents and {action_frame} actions/yaw from {reuse_flat_dir}", flush=True)
        else:
            tmp_act_path = flat_dir / ".rel_actions.tmp.npy"
            tmp_yaw_path = flat_dir / ".yaw.tmp.npy"
            mm_act = np.lib.format.open_memmap(tmp_act_path, mode="w+", dtype=np.float32, shape=(total_frames_upper, 4))
            mm_yaw = np.lib.format.open_memmap(tmp_yaw_path, mode="w+", dtype=np.float32, shape=(total_frames_upper, 1))

            g = 0
            for i in range(N):
                T = int(frames[i])
                traj_path = _resolve_traj_path(traj_paths[i], dataset_root)
                if traj_path is None:
                    raise ValueError(f"Missing traj_path for {scenes[i]}_{tids[i]} at idx={i}")
                if not traj_path.exists():
                    raise FileNotFoundError(f"traj_data not found: {traj_path}")
                with open(traj_path, "rb") as f:
                    traj_data = pickle.load(f)
                delta = np.asarray(traj_data["delta"], dtype=np.float64)
                if delta.shape[0] != T - 1:
                    raise ValueError(f"Delta length mismatch for {scenes[i]}_{tids[i]}: expected={T-1}, got={delta.shape[0]}")
                if "yaw" not in traj_data or len(traj_data["yaw"]) < T:
                    raise ValueError(f"Missing/short yaw in {traj_path} for idx={i}")

                actions, yaw_wrapped = _compute_actions_and_yaw(delta, traj_data["yaw"], T, action_frame)
                mm_act[g : g + T] = actions
                mm_yaw[g : g + T] = yaw_wrapped
                g += T

                lang_raw_rebuilt.append(_format_instruction(instrs[i], traj_data.get("language_action", None)))

                if (i + 1) % 5000 == 0:
                    print(f"[{split} reuse/{action_frame}] Processed {i + 1}/{N} episodes, {g} frames", flush=True)

            assert g == total_frames_upper
            mm_act.flush()
            mm_yaw.flush()
            del mm_act, mm_yaw
            os.replace(tmp_act_path, flat_dir / "rel_actions.npy")
            os.replace(tmp_yaw_path, flat_dir / "yaw.npy")
            print(f"[{split}] Wrote {action_frame} rel_actions.npy + yaw.npy ({g} frames) to {flat_dir}", flush=True)

        if (
            expected_dim is not None
            and reuse_emb.ndim == 2
            and reuse_emb.shape == (N, expected_dim)
        ):
            _force_symlink(reuse_lang_path, out_split_dir / "auto_lang_ann.npy")
            print(f"[{split}] Symlinked matching {expected_dim}D auto_lang_ann.npy from {reuse_lang_path}", flush=True)
        else:
            print(
                f"[{split}] auto_lang_ann.npy dim mismatch (found {reuse_emb.shape}, expected ({N}, {expected_dim})); "
                f"rebuilding with {clip_model_id}...",
                flush=True,
            )
            lang_emb_arr, inferred_dim = _encode_clip_texts(
                lang_raw_rebuilt, clip_model_id, clip_batch_size, expected_lang_dim=lang_dim
            )
            lang_data = {
                "language": {
                    "emb": lang_emb_arr,
                    "raw": np.array(lang_raw_rebuilt, dtype=object),
                },
                "info": {
                    "indx": ep_bounds_ref[:, 0],
                },
            }
            out_lang_path = out_split_dir / "auto_lang_ann.npy"
            if out_lang_path.is_symlink() or out_lang_path.exists():
                out_lang_path.unlink()
            np.save(out_lang_path, lang_data, allow_pickle=True)
            print(f"[{split}] Rebuilt {inferred_dim}D auto_lang_ann.npy at {out_lang_path}", flush=True)
        return

    write_flat = fmt in ("flat", "both")
    write_pkl = fmt in ("pkl", "both")

    if write_flat:
        flat_dir = out_split_dir / "cached_feats_flat"
        flat_dir.mkdir(parents=True, exist_ok=True)
        tmp_lat_path = flat_dir / ".vae_latents.tmp.npy"
        tmp_act_path = flat_dir / ".rel_actions.tmp.npy"
        tmp_rst_path = flat_dir / ".reset.tmp.npy"
        tmp_dsc_path = flat_dir / ".discrete_action.tmp.npy"
        tmp_yaw_path = flat_dir / ".yaw.tmp.npy"
        mm_lat = np.lib.format.open_memmap(tmp_lat_path, mode="w+", dtype=np.float32, shape=(total_frames_upper, 4, 32, 32))
        mm_act = np.lib.format.open_memmap(tmp_act_path, mode="w+", dtype=np.float32, shape=(total_frames_upper, 4))
        mm_rst = np.lib.format.open_memmap(tmp_rst_path, mode="w+", dtype=bool, shape=(total_frames_upper, 1))
        mm_dsc = np.lib.format.open_memmap(tmp_dsc_path, mode="w+", dtype=np.int64, shape=(total_frames_upper, 1))
        mm_yaw = np.lib.format.open_memmap(tmp_yaw_path, mode="w+", dtype=np.float32, shape=(total_frames_upper, 1))
    else:
        flat_dir = None
        mm_lat = mm_act = mm_rst = mm_dsc = mm_yaw = None

    features: dict[int, dict] = {}
    ep_bounds: list[list[int]] = []
    lang_raw: list[str] = []

    g = 0
    skipped = 0

    for i in range(N):
        scene = scenes[i]
        tid = tids[i]
        T = int(frames[i])
        traj_path = _resolve_traj_path(traj_paths[i], dataset_root)

        lat_file = latent_dir / f"{scene}_{tid}_latent.pt"
        if not lat_file.exists():
            print(f"Warning: Latent file not found, skipping: {lat_file}")
            skipped += 1
            continue

        if traj_path is None:
            print(f"Warning: No traj_path for {scene}_{tid}, skipping")
            skipped += 1
            continue
        if not traj_path.exists():
            print(f"Warning: traj_data not found: {traj_path}, skipping")
            skipped += 1
            continue

        data = torch.load(lat_file, map_location="cpu", weights_only=False)
        latents_obj = data["latents"] if isinstance(data, dict) else data
        latents = _extract_latents_f32(latents_obj)  # (T, 4, 32, 32)

        with open(traj_path, "rb") as f:
            traj_data = pickle.load(f)

        delta = np.asarray(traj_data["delta"], dtype=np.float64)  # (T-1, 3)
        lang_action = traj_data.get("language_action", None)

        if latents.shape[0] != T:
            print(f"Warning: Latent length mismatch for {scene}_{tid}: meta={T}, latent={latents.shape[0]}, skipping")
            skipped += 1
            continue
        if delta.shape[0] != T - 1:
            print(f"Warning: Delta length mismatch for {scene}_{tid}: expected={T-1}, got={delta.shape[0]}, skipping")
            skipped += 1
            continue
        if "yaw" not in traj_data or len(traj_data["yaw"]) < T:
            print(f"Warning: Missing/short yaw for {scene}_{tid}, skipping")
            skipped += 1
            continue

        actions, yaw_wrapped = _compute_actions_and_yaw(delta, traj_data["yaw"], T, action_frame)

        resets = np.zeros((T, 1), dtype=bool)
        resets[0, 0] = True
        discrete_acts = np.zeros((T, 1), dtype=np.int64)

        start_g = g
        end_g = g + T

        if write_flat:
            mm_lat[start_g:end_g] = latents
            mm_act[start_g:end_g] = actions
            mm_rst[start_g:end_g] = resets
            mm_dsc[start_g:end_g] = discrete_acts
            mm_yaw[start_g:end_g] = yaw_wrapped

        if write_pkl:
            latent_index = lat_file.stem.replace("_latent", "")
            for t in range(T):
                features[start_g + t] = {
                    "vae_latent": latents[t],
                    "rel_actions": actions[t],
                    "reset": resets[t],
                    "discrete_action": discrete_acts[t],
                    "yaw": yaw_wrapped[t],
                    "source_meta": {
                        "latent_index": latent_index,
                        "traj_path": str(traj_path),
                    },
                }

        g = end_g
        ep_bounds.append([start_g, g])
        lang_raw.append(_format_instruction(instrs[i], lang_action))

        if (i + 1) % 2000 == 0:
            print(f"[{split}] Processed {i + 1}/{N} episodes, {g} frames", flush=True)

    print(f"[{split}] Total: {N} episodes, skipped {skipped}, processed {N - skipped}", flush=True)
    print(f"[{split}] Total frames: {g}", flush=True)

    if g == 0:
        print("No data collected; not saving.")
        return

    if write_flat:
        mm_lat.flush()
        mm_act.flush()
        mm_rst.flush()
        mm_dsc.flush()
        mm_yaw.flush()
        del mm_lat, mm_act, mm_rst, mm_dsc, mm_yaw
        _finalize_memmap(tmp_lat_path, flat_dir / "vae_latents.npy", g, total_frames_upper)
        _finalize_memmap(tmp_act_path, flat_dir / "rel_actions.npy", g, total_frames_upper)
        _finalize_memmap(tmp_rst_path, flat_dir / "reset.npy", g, total_frames_upper)
        _finalize_memmap(tmp_dsc_path, flat_dir / "discrete_action.npy", g, total_frames_upper)
        _finalize_memmap(tmp_yaw_path, flat_dir / "yaw.npy", g, total_frames_upper)
        print(f"[{split}] Saved flat memmap arrays to {flat_dir}", flush=True)

    if write_pkl:
        with open(out_split_dir / "cached_feats.pkl", "wb") as f:
            pickle.dump(features, f)

    lang_emb_arr, inferred_dim = _encode_clip_texts(
        lang_raw, clip_model_id, clip_batch_size, expected_lang_dim=lang_dim
    )

    ep_bounds_arr = np.array(ep_bounds, dtype=np.int32)
    np.save(out_split_dir / "ep_start_end_ids.npy", ep_bounds_arr)

    lang_data = {
        "language": {
            "emb": lang_emb_arr,
            "raw": np.array(lang_raw, dtype=object),
        },
        "info": {
            "indx": ep_bounds_arr[:, 0],
        },
    }
    np.save(out_split_dir / "auto_lang_ann.npy", lang_data, allow_pickle=True)

    print(
        f"[{split}] Saved metadata & {inferred_dim}D language ({clip_model_id}):\n"
        f"  {out_split_dir / 'ep_start_end_ids.npy'}\n"
        f"  {out_split_dir / 'auto_lang_ann.npy'}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Build social cache from latents and traj_data.pkl")
    parser.add_argument("--dataset_root", type=str, required=True, help="Root dir of social dataset")
    parser.add_argument("--split", type=str, default="training", help="Processed split name")
    parser.add_argument("--lang_dim", type=int, default=None, help="Expected CLIP hidden_size (inferred from model if None)")
    parser.add_argument("--clip_model", type=str, default=DEFAULT_CLIP_MODEL, help="HuggingFace CLIP text model ID")
    parser.add_argument("--output_root", type=str, default="data/social_cached")
    parser.add_argument("--format", type=str, default="flat", choices=["flat", "pkl", "both"])
    parser.add_argument("--clip_batch_size", type=int, default=256)
    parser.add_argument("--action-frame", "--action_frame", dest="action_frame", type=str, default="ego", choices=["ego", "world"])
    parser.add_argument("--reuse-from", "--reuse_from", dest="reuse_from", type=str, default=None)
    parser.add_argument("--reuse-actions", "--reuse_actions", dest="reuse_actions", action="store_true")
    args = parser.parse_args()

    build_cache(
        Path(args.dataset_root),
        args.split,
        lang_dim=args.lang_dim,
        output_root=Path(args.output_root),
        fmt=args.format,
        clip_batch_size=args.clip_batch_size,
        action_frame=args.action_frame,
        reuse_from=Path(args.reuse_from) if args.reuse_from else None,
        clip_model_id=args.clip_model,
        reuse_actions=args.reuse_actions,
    )


if __name__ == "__main__":
    main()
