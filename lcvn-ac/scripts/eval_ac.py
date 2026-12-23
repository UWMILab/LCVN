#!/usr/bin/env python3
"""
Standalone leak-free Open-Loop Track 1 evaluator for LCVN-AC.

- Reconstructs LUMOS from ckpt["hyper_parameters"] (fails loudly on weight mismatch)
- Uses ONLY initial latent s_0 and CLIP-L/14 instruction embedding / raw_instruction
- Supports dual --stop-mode {autonomous, oracle_len} (default: autonomous)
- Zero yaw_0 / n_steps leakage in autonomous mode; pure ego WM passthrough
- Computes full RoboWorld '26 Track 1 metrics (SR, ATE, RPE, FRF, HTF, Composite Score)
"""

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

import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

_AC_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _AC_ROOT.parent
_WM_ROOT = _REPO_ROOT / "lcvn-wm"
for p in (str(_AC_ROOT), str(_WM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lcvn_ac.behavior_models.lumos import LUMOS
from lcvn_ac.utils.track1_metrics import (
    composite_score,
    coords_to_evo_traj,
    eval_ate_rpe,
    full_route_fidelity,
    get_sr_min_radius,
    heading_and_turn_fidelity,
    integrate_ego_trajectory,
    success_rate,
)


def _extract_z_plan(model: LUMOS, code_0: torch.Tensor, latent_goal: torch.Tensor, deterministic: bool) -> Optional[torch.Tensor]:
    if not getattr(model, "use_plan", True):
        return None
    pp_state = model.plan_proposal(code_0, latent_goal)
    B = code_0.shape[0]
    if hasattr(pp_state, "logit"):
        if deterministic:
            probs = torch.softmax(
                pp_state.logit.reshape(B, model.dist.category_size, model.dist.class_size),
                dim=-1,
            )
            return torch.flatten(probs, start_dim=-2, end_dim=-1)
        return model.dist.sample_latent_plan(model.dist.get_dist(pp_state))
    if deterministic and hasattr(pp_state, "mean"):
        return pp_state.mean
    return model.dist.sample_latent_plan(model.dist.get_dist(pp_state))


def load_lumos_for_eval(
    ckpt_path: Optional[str],
    dfot_ckpt: str,
    dfot_config: Optional[str],
    vae_ckpt: Optional[str] = "../outputs/vae.ckpt",
    denoise_steps: int = 10,
    device: str = "cuda",
) -> LUMOS:
    effective_vae_ckpt = vae_ckpt or "../outputs/vae.ckpt"
    ckpt = None
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    hp_raw = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
    if isinstance(hp_raw, (dict, DictConfig)) and "action_decoder" in hp_raw:
        hp_container = (
            OmegaConf.to_container(hp_raw, resolve=True)
            if isinstance(hp_raw, DictConfig)
            else hp_raw
        )
        hp_cfg = OmegaConf.create(hp_container)
        with open_dict(hp_cfg):
            if "lcvn_worldmodel" not in hp_cfg or hp_cfg.lcvn_worldmodel is None:
                hp_cfg.lcvn_worldmodel = {}
            hp_cfg.lcvn_worldmodel.enabled = True
            hp_cfg.lcvn_worldmodel.dfot_checkpoint_path = dfot_ckpt
            hp_cfg.dfot_checkpoint_path = dfot_ckpt
            if dfot_config is not None:
                hp_cfg.lcvn_worldmodel.dfot_config_path = dfot_config
                hp_cfg.dfot_config_path = dfot_config
            hp_cfg.lcvn_worldmodel.dfot_vae_checkpoint_path = effective_vae_ckpt
            hp_cfg.dfot_vae_checkpoint_path = effective_vae_ckpt
            hp_cfg.predict_diffusion_steps = int(denoise_steps)

        valid_params = set(inspect.signature(LUMOS.__init__).parameters.keys()) - {"self"}
        init_kwargs = {k: hp_cfg[k] for k in hp_cfg.keys() if k in valid_params}
        model = LUMOS(**init_kwargs)
    else:
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        cfg_dir = _AC_ROOT / "config"
        with initialize_config_dir(version_base="1.3", config_dir=str(cfg_dir)):
            cfg = compose(config_name="train_dfot")

        with open_dict(cfg):
            cfg.behavior_model.lcvn_worldmodel.enabled = True
            cfg.behavior_model.lcvn_worldmodel.dfot_checkpoint_path = dfot_ckpt
            if dfot_config:
                cfg.behavior_model.lcvn_worldmodel.dfot_config_path = dfot_config
            cfg.behavior_model.lcvn_worldmodel.dfot_vae_checkpoint_path = effective_vae_ckpt
            cfg.behavior_model.predict_diffusion_steps = int(denoise_steps)
        model = instantiate(cfg.behavior_model)

    if ckpt is not None:
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        real_missing = [
            k
            for k in missing
            if not (
                k.startswith("dfot_inferencer.")
                or k.startswith("_fallback_clip")
                or k == "_stage3b_step_count"
            )
        ]
        real_unexpected = [
            k for k in unexpected if not (k.startswith("dfot_inferencer.") or k.startswith("_fallback_clip"))
        ]
        if real_missing or real_unexpected:
            raise RuntimeError(
                f"[eval_ac] Checkpoint weight mismatch for {ckpt_path}: "
                f"missing={real_missing[:10]} (total {len(real_missing)}), "
                f"unexpected={real_unexpected[:10]} (total {len(real_unexpected)})"
            )

    model = model.to(device).eval()
    model._ensure_dfot_inferencer()
    return model


_TRACK1_SPLIT_MAP = {
    "validation_seen": "val_seen",
    "validation_unseen": "val_unseen",
    "testing": "test",
}


def to_track1_split(split_name: str) -> str:
    return _TRACK1_SPLIT_MAP.get(split_name, split_name)


def _load_episode_ids(episode_ids_json: Optional[str]):
    if not episode_ids_json:
        return None
    data = json.loads(Path(episode_ids_json).read_text())
    if isinstance(data, dict) and "episodes" in data and isinstance(data["episodes"], list):
        return [
            str(item["episode_id"]) if isinstance(item, dict) else str(item)
            for item in data["episodes"]
        ]
    if isinstance(data, list):
        return [str(item) for item in data]
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    raise ValueError(f"Unsupported episode_ids_json structure in {episode_ids_json}")


def _resolve_episode_id(ep_i: int, episode_ids_ref) -> str:
    if episode_ids_ref is None:
        return str(ep_i)
    if isinstance(episode_ids_ref, list):
        if ep_i >= len(episode_ids_ref):
            raise IndexError(f"Episode index {ep_i} out of bounds for episode_ids_json (len={len(episode_ids_ref)})")
        return episode_ids_ref[ep_i]
    return episode_ids_ref.get(str(ep_i), str(ep_i))


def _validate_submission_actions(ep_idx: int, action_seq: List[List[float]]) -> None:
    if not (1 <= len(action_seq) <= 64):
        raise ValueError(f"Episode {ep_idx} action length {len(action_seq)} outside [1, 64]")
    for t, act in enumerate(action_seq):
        if len(act) != 3:
            raise ValueError(f"Episode {ep_idx} step {t} expected 3D [dx, dy, dyaw], got {len(act)}")
        dx, dy, dyaw = float(act[0]), float(act[1]), float(act[2])
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dyaw)):
            raise ValueError(f"Episode {ep_idx} step {t} contains non-finite action {act}")
        if math.hypot(dx, dy) > 2.46:
            raise ValueError(f"Episode {ep_idx} step {t} hypot={math.hypot(dx, dy):.4f} > 2.46")
        if abs(dyaw) > 6.29:
            raise ValueError(f"Episode {ep_idx} step {t} |dyaw|={abs(dyaw):.4f} > 6.29")


def summarize_per_episode_results(
    per_ep_results: List[Dict[str, float]],
    all_step_lengths: List[float],
    split_name: str,
    stop_mode: str,
    elapsed_sec: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _ = all_step_lengths  # retained for signature compatibility
    def _mean_opt(key: str) -> float:
        vals = [r[key] for r in per_ep_results if key in r and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    summary: Dict[str, Any] = {
        "split": split_name,
        "action_frame": "ego",
        "ate_rpe_backend": "evo",
        "stop_mode": stop_mode,
        "oracle_len_diagnostic": bool(stop_mode == "oracle_len"),
        "episodes": len(per_ep_results),
        "elapsed_sec": float(elapsed_sec),
        "score": _mean_opt("score"),
        "frf": _mean_opt("frf"),
        "htf": _mean_opt("htf"),
        "rpe": _mean_opt("rpe"),
        "rpe_trans": _mean_opt("rpe_trans"),
        "rpe_rot": _mean_opt("rpe_rot"),
        "sr": _mean_opt("sr"),
        "always_stop_sr": _mean_opt("always_stop_sr"),
        "ate": _mean_opt("ate"),
        "pred_len_mean": _mean_opt("pred_len"),
        "gt_len_mean": _mean_opt("gt_len"),
        "len_ratio_mean": _mean_opt("len_ratio"),
        "early_stop_ratio": _mean_opt("early_stop"),
    }
    if extra:
        summary.update(extra)
    return summary


@torch.no_grad()
def evaluate_split(
    model: LUMOS,
    split_dir: Path,
    device: str,
    max_episodes: Optional[int] = None,
    eval_stride: int = 1,
    batch_size: int = 16,
    deterministic: bool = True,
    warm_start_mode: str = "none",
    stop_mode: str = "autonomous",
    stop_threshold: float = 0.55,
    stop_patience: int = 2,
    min_steps: int = 1,
    max_steps: int = 64,
    shard_idx: int = 0,
    num_shards: int = 1,
    save_per_episode_json: Optional[str] = None,
    save_rollout_traces: Optional[str] = None,
    export_submission_json: Optional[str] = None,
    episode_ids_json: Optional[str] = None,
) -> Dict[str, Any]:
    flat_dir = split_dir / "cached_feats_flat"
    vae_latents_mm = np.load(flat_dir / "vae_latents.npy", mmap_mode="r")
    rel_actions_mm = np.load(flat_dir / "rel_actions.npy", mmap_mode="r")

    ep_bounds = np.load(split_dir / "ep_start_end_ids.npy")
    lang_data = np.load(split_dir / "auto_lang_ann.npy", allow_pickle=True).item()
    lang_embs = lang_data["language"]["emb"]
    lang_raws = lang_data["language"].get("raw", lang_data["language"].get("ann"))

    expected_lang_dim = int(model.stop_head.lang_dim)
    if lang_embs.ndim != 2 or lang_embs.shape[1] != expected_lang_dim:
        raise ValueError(
            f"Language cache dim mismatch in {split_dir}: got {lang_embs.shape}, expected (*, {expected_lang_dim}). "
            f"Rebuild cache with CLIP-L/14 (768D)."
        )

    total_eps = len(ep_bounds)
    if int(eval_stride) < 1:
        raise ValueError(f"eval_stride must be >= 1, got {eval_stride}")
    if int(min_steps) < 1:
        raise ValueError(f"min_steps must be >= 1, got {min_steps}")
    all_indices = list(range(0, total_eps, int(eval_stride)))
    if max_episodes is not None:
        all_indices = all_indices[: int(max_episodes)]
    ep_indices = [ep_i for k, ep_i in enumerate(all_indices) if (k % num_shards) == shard_idx]

    per_ep_results: List[Dict[str, float]] = []
    all_step_lengths: List[float] = []
    rollout_traces: List[Dict[str, Any]] = []
    submission_records: List[Dict[str, Any]] = []
    submission_ep_indices: List[int] = []
    episode_ids_ref = _load_episode_ids(episode_ids_json)
    track1_split = to_track1_split(split_dir.name)
    sr_min_radius = get_sr_min_radius(split_dir.name)

    t_start = time.time()
    use_encoded_obs = bool(getattr(model, "use_encoded_obs_for_ac", False))
    shard_total = len(ep_indices)

    for b_start in range(0, shard_total, batch_size):
        b_idx_list = ep_indices[b_start : b_start + batch_size]
        B = len(b_idx_list)
        gt_n_steps_list = [max(int(ep_bounds[i][1] - ep_bounds[i][0]) - 1, 1) for i in b_idx_list]
        rollout_max = min(max(gt_n_steps_list), int(max_steps)) if stop_mode == "oracle_len" else int(max_steps)

        s0_np = np.stack([vae_latents_mm[int(ep_bounds[i][0])] for i in b_idx_list], axis=0)
        s0 = torch.from_numpy(np.array(s0_np, dtype=np.float32)).to(device)
        clip_np = np.stack([lang_embs[i] for i in b_idx_list], axis=0)
        clip_t = torch.from_numpy(np.array(clip_np, dtype=np.float32)).to(device)
        raw_insts = [str(lang_raws[i]) if lang_raws is not None and lang_raws[i] is not None else "" for i in b_idx_list]

        code_0 = model.perceptual_encoder(torch.flatten(s0, start_dim=1))
        latent_goal = model.language_goal(clip_t)
        z_plan = _extract_z_plan(model, code_0, latent_goal, deterministic=deterministic)

        cached_i_clip = (
            model.dfot_inferencer.encode_instructions(raw_insts, B)
            if hasattr(model.dfot_inferencer, "encode_instructions")
            else None
        )
        v_0_cached = model.stop_head.encode_visual(s0)
        g_lang_cached = model.stop_head.encode_lang(clip_t)

        state_cur = s0
        hist_lat = state_cur.unsqueeze(1).repeat(1, 4, 1, 1, 1)
        hist_act = torch.zeros((B, 4, 4), device=device, dtype=torch.float32)
        hist_act[:, :3, 3] = 0.1

        net_x = np.zeros(B, dtype=np.float64)
        net_y = np.zeros(B, dtype=np.float64)
        net_yaw = np.zeros(B, dtype=np.float64)
        cum_len = np.zeros(B, dtype=np.float64)
        cum_abs_yaw = np.zeros(B, dtype=np.float64)

        done = np.zeros(B, dtype=bool)
        patience_cnt = np.zeros(B, dtype=np.int64)
        pred_actions_per_ep: List[List[List[float]]] = [[] for _ in range(B)]
        stop_probs_per_ep: List[List[float]] = [[] for _ in range(B)]

        for k in range(rollout_max):
            denom = cum_len + 1e-3
            geom_np = np.stack(
                [
                    np.sin(net_yaw),
                    np.cos(net_yaw) - 1.0,
                    net_x / denom,
                    net_y / denom,
                    np.clip(cum_abs_yaw / math.pi, 0.0, 2.0),
                ],
                axis=-1,
            ).astype(np.float32)
            geom_t = torch.from_numpy(geom_np).to(device)
            step_t = torch.full((B,), k, device=device, dtype=torch.long)

            stop_logit, _ = model.stop_head(
                state_cur,
                None,
                None,
                geom_t,
                step_t,
                v_0_cached=v_0_cached,
                g_lang_cached=g_lang_cached,
            )
            stop_prob_np = torch.sigmoid(stop_logit).detach().cpu().numpy()

            for bi in range(B):
                if done[bi]:
                    continue
                stop_probs_per_ep[bi].append(float(stop_prob_np[bi]))
                if stop_mode == "autonomous":
                    if k >= int(min_steps):
                        if stop_prob_np[bi] >= float(stop_threshold):
                            patience_cnt[bi] += 1
                            if patience_cnt[bi] >= int(stop_patience):
                                done[bi] = True
                        else:
                            patience_cnt[bi] = 0
                elif stop_mode == "oracle_len":
                    if k >= gt_n_steps_list[bi]:
                        done[bi] = True
                else:
                    raise ValueError(f"Unsupported stop_mode: {stop_mode}")

            if bool(done.all()):
                break

            flat_state = torch.flatten(state_cur, start_dim=1)
            feat = model.perceptual_encoder(flat_state) if use_encoded_obs else flat_state
            if deterministic:
                _, means = model.action_decoder(feat, latent_goal, z_plan)
                a_hat = torch.tanh(means) * model.action_decoder.scale
            else:
                a_hat, _, _, _ = model.action_decoder.get_action(feat, latent_goal, z_plan)

            a_np = a_hat[:, :3].detach().cpu().numpy()
            for bi in range(B):
                if done[bi]:
                    continue
                dx_e, dy_e, dyaw = float(a_np[bi, 0]), float(a_np[bi, 1]), float(a_np[bi, 2])
                pred_actions_per_ep[bi].append([dx_e, dy_e, dyaw])
                c_y, s_y = math.cos(net_yaw[bi]), math.sin(net_yaw[bi])
                net_x[bi] += c_y * dx_e - s_y * dy_e
                net_y[bi] += s_y * dx_e + c_y * dy_e
                net_yaw[bi] += math.atan2(math.sin(dyaw), math.cos(dyaw))
                cum_len[bi] += math.hypot(dx_e, dy_e)
                cum_abs_yaw[bi] += abs(dyaw)

            if k + 1 < rollout_max:
                dfot_act = torch.zeros((B, 4), device=device, dtype=torch.float32)
                dfot_act[:, :3] = a_hat[:, :3]
                dfot_act[:, 3] = 0.1

                if warm_start_mode == "causal" and k < 3:
                    next_gt_list = []
                    for bi, ep_i in enumerate(b_idx_list):
                        s_idx, e_idx = int(ep_bounds[ep_i][0]), int(ep_bounds[ep_i][1])
                        frame_idx = min(s_idx + k + 1, e_idx - 1)
                        next_gt_list.append(vae_latents_mm[frame_idx])
                    if k == 0:
                        hist_act[:, 3] = dfot_act
                    else:
                        hist_lat = torch.cat([hist_lat[:, 1:], state_cur.unsqueeze(1)], dim=1)
                        hist_act = torch.cat([hist_act[:, 1:], dfot_act.unsqueeze(1)], dim=1)
                    state_cur = torch.from_numpy(np.array(np.stack(next_gt_list, axis=0), dtype=np.float32)).to(device)
                else:
                    if k == 0:
                        hist_act[:, 3] = dfot_act
                    else:
                        hist_lat = torch.cat([hist_lat[:, 1:], state_cur.unsqueeze(1)], dim=1)
                        hist_act = torch.cat([hist_act[:, 1:], dfot_act.unsqueeze(1)], dim=1)
                    state_cur, _ = model.dfot_inferencer.predict(
                        hist_lat, hist_act, return_rgb=False, instructions=raw_insts, i_clip=cached_i_clip
                    )

        for bi, ep_i in enumerate(b_idx_list):
            s_idx, e_idx = int(ep_bounds[ep_i][0]), int(ep_bounds[ep_i][1])
            n_steps = (e_idx - s_idx) - 1
            gt_deltas = np.array(rel_actions_mm[s_idx : s_idx + n_steps, :3], dtype=np.float64)
            pred_seq = pred_actions_per_ep[bi]
            assert 1 <= len(pred_seq) <= int(max_steps), f"Invalid rollout len {len(pred_seq)}"

            pred_xy, pred_yaw = integrate_ego_trajectory(pred_seq)
            ref_xy, ref_yaw = integrate_ego_trajectory(gt_deltas)
            step_lens = np.sqrt(gt_deltas[:, 0] ** 2 + gt_deltas[:, 1] ** 2) if n_steps > 0 else np.zeros(1)
            avg_step_len = float(np.mean(step_lens))
            all_step_lengths.extend(step_lens.tolist())

            pred_arr = np.column_stack([np.asarray(pred_xy, dtype=np.float64), np.asarray(pred_yaw, dtype=np.float64)])
            ref_arr = np.column_stack([np.asarray(ref_xy, dtype=np.float64), np.asarray(ref_yaw, dtype=np.float64)])
            if len(ref_arr) >= 2 and len(pred_arr) >= 2:
                ate, rpe_trans, rpe_rot = eval_ate_rpe(coords_to_evo_traj(ref_arr), coords_to_evo_traj(pred_arr))
            else:
                ate, rpe_trans, rpe_rot = float("nan"), float("nan"), float("nan")
            frf = float(full_route_fidelity(pred_xy, ref_xy))
            htf = float(heading_and_turn_fidelity(pred_xy, pred_yaw, ref_xy, ref_yaw))
            sr = float(success_rate(pred_xy, ref_xy[-1], avg_step_len, min_radius=sr_min_radius))
            always_stop_sr = float(success_rate([ref_xy[0]], ref_xy[-1], avg_step_len, min_radius=sr_min_radius))
            rpe = rpe_trans
            score = float(composite_score(sr, ate, rpe, frf, htf)) if (math.isfinite(ate) and math.isfinite(rpe)) else float("nan")
            t1 = {
                "score": score,
                "frf": frf,
                "htf": htf,
                "rpe": rpe,
                "rpe_trans": rpe_trans,
                "rpe_rot": rpe_rot,
                "sr": sr,
                "always_stop_sr": always_stop_sr,
                "ate": ate,
                "pred_len": float(len(pred_seq)),
                "gt_len": float(n_steps),
                "len_ratio": float(len(pred_seq)) / float(max(n_steps, 1)),
                "early_stop": float(len(pred_seq) <= 1),
            }
            per_ep_results.append(dict(t1))
            if save_rollout_traces:
                rollout_traces.append(
                    {
                        "ep_idx": int(ep_i),
                        "gt_len": int(n_steps),
                        "pred_len": int(len(pred_seq)),
                        "avg_step_len": avg_step_len,
                        "stop_probs": stop_probs_per_ep[bi],
                        "actions": pred_seq,
                        "gt_deltas": gt_deltas.tolist(),
                    }
                )
            if export_submission_json:
                _validate_submission_actions(ep_i, pred_seq)
                submission_records.append(
                    {
                        "episode_id": _resolve_episode_id(int(ep_i), episode_ids_ref),
                        "actions": [[float(x) for x in act] for act in pred_seq],
                    }
                )
                submission_ep_indices.append(int(ep_i))

        if (b_start // batch_size + 1) % 5 == 0 or (b_start + B) == shard_total:
            elapsed = time.time() - t_start
            print(
                f"[eval_ac shard {shard_idx}/{num_shards}] {split_dir.name} ({stop_mode}): {b_start + B}/{shard_total} eps ({elapsed:.1f}s)",
                flush=True,
            )

    summary = summarize_per_episode_results(
        per_ep_results=per_ep_results,
        all_step_lengths=all_step_lengths,
        split_name=split_dir.name,
        stop_mode=stop_mode,
        elapsed_sec=time.time() - t_start,
        extra={
            "stop_threshold": float(stop_threshold),
            "stop_patience": int(stop_patience),
            "min_steps": int(min_steps),
            "max_steps": int(max_steps),
        },
    )

    if save_per_episode_json:
        pe_p = Path(save_per_episode_json)
        pe_p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "stop_mode": stop_mode,
            "per_ep": per_ep_results,
            "step_lengths": all_step_lengths,
        }
        if save_rollout_traces:
            payload["traces"] = rollout_traces
        if export_submission_json:
            payload["submission"] = {
                "split": track1_split,
                "episodes": submission_records,
            }
            payload["submission_ep_indices"] = submission_ep_indices
        pe_p.write_text(json.dumps(payload))

    if save_rollout_traces and not save_per_episode_json:
        tr_p = Path(save_rollout_traces)
        tr_p.parent.mkdir(parents=True, exist_ok=True)
        tr_p.write_text(json.dumps({"split": split_dir.name, "traces": rollout_traces}))

    if export_submission_json and not save_per_episode_json:
        sub_p = Path(export_submission_json)
        sub_p.parent.mkdir(parents=True, exist_ok=True)
        sub_p.write_text(
            json.dumps(
                {
                    "split": track1_split,
                    "episodes": submission_records,
                }
            )
        )

    return summary


def main():
    parser = argparse.ArgumentParser(description="Open-Loop Track 1 evaluation for LCVN-AC")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to LCVN-AC checkpoint")
    parser.add_argument("--split", type=str, default="validation_seen", choices=["validation_seen", "validation_unseen"])
    parser.add_argument("--data-root", type=str, default="../lcvn-wm/data/lcvn")
    parser.add_argument("--dfot-ckpt", type=str, default="../outputs/social_dit_xl_lang.ckpt")
    parser.add_argument("--dfot-config", type=str, default=None)
    parser.add_argument("--vae-ckpt", type=str, default="../outputs/vae.ckpt")
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--eval-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--warm-start-mode", type=str, default="none", choices=["none", "causal"])
    parser.add_argument("--stop-mode", type=str, default="autonomous", choices=["autonomous", "oracle_len"])
    parser.add_argument("--stop-threshold", type=float, default=0.55)
    parser.add_argument("--stop-patience", type=int, default=2)
    parser.add_argument("--min-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--save-per-episode-json", type=str, default=None)
    parser.add_argument("--save-rollout-traces", type=str, default=None)
    parser.add_argument("--export-submission-json", type=str, default=None)
    parser.add_argument("--episode-ids-json", type=str, default=None)
    args = parser.parse_args()

    model = load_lumos_for_eval(
        ckpt_path=args.ckpt,
        dfot_ckpt=args.dfot_ckpt,
        dfot_config=args.dfot_config,
        vae_ckpt=args.vae_ckpt,
        denoise_steps=args.denoise_steps,
        device=args.device,
    )

    summary = evaluate_split(
        model=model,
        split_dir=Path(args.data_root) / args.split,
        device=args.device,
        max_episodes=args.max_episodes,
        eval_stride=args.eval_stride,
        batch_size=args.batch_size,
        deterministic=not args.stochastic,
        warm_start_mode=args.warm_start_mode,
        stop_mode=args.stop_mode,
        stop_threshold=args.stop_threshold,
        stop_patience=args.stop_patience,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        save_per_episode_json=args.save_per_episode_json,
        save_rollout_traces=args.save_rollout_traces,
        export_submission_json=args.export_submission_json,
        episode_ids_json=args.episode_ids_json,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
