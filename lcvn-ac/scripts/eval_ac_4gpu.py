#!/usr/bin/env python3
"""
Launch multi-GPU parallel sharded eval_ac.py and aggregate exact global Track 1 metrics.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_AC_ROOT = Path(__file__).resolve().parents[1]
if str(_AC_ROOT) not in sys.path:
    sys.path.insert(0, str(_AC_ROOT))

from scripts.eval_ac import summarize_per_episode_results, to_track1_split


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU parallel sharded Track 1 evaluation")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--split", type=str, default="validation_seen", choices=["validation_seen", "validation_unseen"])
    parser.add_argument("--data-root", type=str, default="../lcvn-wm/data/lcvn")
    parser.add_argument("--dfot-ckpt", type=str, default="../outputs/social_dit_xl_lang.ckpt")
    parser.add_argument("--dfot-config", type=str, default=None)
    parser.add_argument("--vae-ckpt", type=str, default=None)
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
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-rollout-traces", type=str, default=None)
    parser.add_argument("--export-submission-json", type=str, default=None)
    parser.add_argument("--episode-ids-json", type=str, default=None)
    args = parser.parse_args()

    eval_script = Path(__file__).resolve().parent / "eval_ac.py"
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="eval_ac_4gpu_", dir=os.environ.get("TMPDIR", "/tmp")) as tmpdir:
        tmp_p = Path(tmpdir)
        procs = []
        shard_files = []
        for rank in range(args.num_gpus):
            sf = tmp_p / f"shard_{rank}.json"
            shard_files.append(sf)
            cmd = [
                sys.executable,
                str(eval_script),
                "--split",
                args.split,
                "--data-root",
                args.data_root,
                "--dfot-ckpt",
                args.dfot_ckpt,
                "--denoise-steps",
                str(args.denoise_steps),
                "--eval-stride",
                str(args.eval_stride),
                "--batch-size",
                str(args.batch_size),
                "--warm-start-mode",
                args.warm_start_mode,
                "--stop-mode",
                args.stop_mode,
                "--stop-threshold",
                str(args.stop_threshold),
                "--stop-patience",
                str(args.stop_patience),
                "--min-steps",
                str(args.min_steps),
                "--max-steps",
                str(args.max_steps),
                "--device",
                f"cuda:{rank}",
                "--shard-idx",
                str(rank),
                "--num-shards",
                str(args.num_gpus),
                "--save-per-episode-json",
                str(sf),
            ]
            if args.vae_ckpt:
                cmd.extend(["--vae-ckpt", args.vae_ckpt])
            if args.dfot_config:
                cmd.extend(["--dfot-config", args.dfot_config])
            if args.ckpt:
                cmd.extend(["--ckpt", args.ckpt])
            if args.max_episodes is not None:
                cmd.extend(["--max-episodes", str(args.max_episodes)])
            if args.stochastic:
                cmd.append("--stochastic")
            if args.save_rollout_traces:
                cmd.extend(["--save-rollout-traces", args.save_rollout_traces])
            if args.export_submission_json:
                cmd.extend(["--export-submission-json", args.export_submission_json])
            if args.episode_ids_json:
                cmd.extend(["--episode-ids-json", args.episode_ids_json])
            procs.append((rank, subprocess.Popen(cmd)))

        failed = []
        for rank, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((rank, rc))
        if failed:
            raise RuntimeError(f"eval_ac_4gpu shard failures: {failed}")

        per_ep_all = []
        step_lens_all = []
        traces_all = []
        submission_pairs = []
        for sf in shard_files:
            d = json.loads(sf.read_text())
            per_ep_all.extend(d["per_ep"])
            step_lens_all.extend(d["step_lengths"])
            if "traces" in d:
                traces_all.extend(d["traces"])
            if "submission" in d:
                sub_eps = d["submission"]["episodes"]
                sub_idxs = d.get("submission_ep_indices", list(range(len(sub_eps))))
                submission_pairs.extend(zip(sub_idxs, sub_eps))

    summary = summarize_per_episode_results(
        per_ep_results=per_ep_all,
        all_step_lengths=step_lens_all,
        split_name=args.split,
        stop_mode=args.stop_mode,
        elapsed_sec=time.time() - t0,
        extra={
            "num_gpus": int(args.num_gpus),
            "eval_stride": int(args.eval_stride),
            "stop_threshold": float(args.stop_threshold),
            "stop_patience": int(args.stop_patience),
            "min_steps": int(args.min_steps),
            "max_steps": int(args.max_steps),
        },
    )

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    if args.save_rollout_traces:
        traces_all.sort(key=lambda r: r["ep_idx"])
        tr_p = Path(args.save_rollout_traces)
        tr_p.parent.mkdir(parents=True, exist_ok=True)
        tr_p.write_text(json.dumps({"split": args.split, "traces": traces_all}))

    if args.export_submission_json:
        submission_pairs.sort(key=lambda pair: pair[0])
        sub_p = Path(args.export_submission_json)
        sub_p.parent.mkdir(parents=True, exist_ok=True)
        sub_p.write_text(
            json.dumps(
                {
                    "split": to_track1_split(args.split),
                    "episodes": [rec for _, rec in submission_pairs],
                }
            )
        )

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
