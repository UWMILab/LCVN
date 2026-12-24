"""Offline batched multi-GPU VQ token pre-encoder for LCVN-Uni.

Encodes every frame image in {data_dir}/lcvn/{train,val_seen,val_unseen}/<traj_dir>/*.{jpg,png,jpeg}
into compact uint16 Chameleon BPE image token IDs (784 tokens per 448x448 image).

Storage layout per split under --out_dir/{split}/:
  - tokens_k0.npy: shape (N_frames, image_seq_length), dtype uint16
  - traj_offsets.json: {"<traj_dir>": [start_row, num_frames], ...}
  - meta.json: metadata including id_space="bpe", resolution, image_seq_length, total_frames

Usage (4 GPUs):
  torchrun --nproc_per_node=4 scripts/preencode_vq_tokens.py \
    --base_model_path /data/lcvn_uni/models/Anole-7b-v0.1-hf \
    --data_dir /data/lcvn_uni/LCVN/data/lcvn \
    --out_dir /data/lcvn_uni/vq_cache_448 \
    --batch_size 64 \
    --splits train val_seen val_unseen
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoProcessor

import sys
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from lcvnuni.wrapped_visualizer import AnoleforConditionalGeneration


def _list_traj_images(split_dir: str):
    traj_entries = []
    if not os.path.isdir(split_dir):
        return traj_entries
    for traj_name in sorted(os.listdir(split_dir)):
        tdir = os.path.join(split_dir, traj_name)
        if not os.path.isdir(tdir):
            continue
        files = []
        for fn in os.listdir(tdir):
            if fn.lower().endswith((".jpg", ".png", ".jpeg")):
                stem = os.path.splitext(fn)[0]
                if stem.isdigit():
                    files.append((int(stem), os.path.join(tdir, fn)))
        if not files:
            continue
        files.sort(key=lambda x: x[0])
        traj_entries.append((traj_name, [p for _, p in files]))
    return traj_entries


def _load_pil(path: str):
    with Image.open(path) as img:
        return img.convert("RGB")


def _encode_split(split, split_dir, out_dir, vq_model, bpe_fn, processor, batch_size, rank, world_size, io_workers):
    split_out = os.path.join(out_dir, split)
    os.makedirs(split_out, exist_ok=True)
    merged_meta_path = os.path.join(split_out, "meta.json")
    if os.path.isfile(merged_meta_path):
        if rank == 0:
            print(f"[{split}] Already completed ({merged_meta_path}), skipping.")
        if dist.is_initialized():
            dist.barrier()
        return

    all_trajs = _list_traj_images(split_dir)
    if not all_trajs:
        if rank == 0:
            print(f"[{split}] No trajectories found in {split_dir}, skipping.")
        return

    shard_trajs = all_trajs[rank::world_size]
    shard_paths = []
    shard_offsets = {}
    cur = 0
    for traj_name, paths in shard_trajs:
        shard_offsets[traj_name] = [cur, len(paths)]
        shard_paths.extend(paths)
        cur += len(paths)

    shard_npy = os.path.join(split_out, f"shard_{rank}_k0.npy")
    shard_off_json = os.path.join(split_out, f"shard_{rank}_offsets.json")

    if rank == 0:
        total_all = sum(len(p) for _, p in all_trajs)
        print(f"[{split}] Total trajs={len(all_trajs)}, total_frames={total_all}, world_size={world_size}")
    print(f"[{split}][rank {rank}] Encoding {len(shard_trajs)} trajs ({len(shard_paths)} frames) -> {shard_npy}")

    t0 = time.time()
    n_frames = len(shard_paths)
    seq_len = int(processor.image_seq_length) if hasattr(processor, "image_seq_length") else 784
    out_arr = np.empty((n_frames, seq_len), dtype=np.uint16)

    device = next(vq_model.parameters()).device
    with ThreadPoolExecutor(max_workers=io_workers) as pool, torch.no_grad():
        for start in range(0, n_frames, batch_size):
            end = min(start + batch_size, n_frames)
            batch_paths = shard_paths[start:end]
            pil_imgs = list(pool.map(_load_pil, batch_paths))
            pv = processor.image_processor(pil_imgs, return_tensors="pt")["pixel_values"]
            pv = pv.to(device=device, dtype=torch.bfloat16, non_blocking=True)
            _, _, img_toks = vq_model.encode(pv)
            bpe_toks = bpe_fn(img_toks)
            bpe_cpu = bpe_toks.reshape(end - start, seq_len).to(torch.int32).cpu().numpy()
            if bpe_cpu.min() < 0 or bpe_cpu.max() > 65535:
                raise ValueError(f"BPE image token out of uint16 range: min={bpe_cpu.min()}, max={bpe_cpu.max()}")
            out_arr[start:end] = bpe_cpu.astype(np.uint16)

            done = end
            if rank == 0 and ((start // batch_size) % 100 == 0 or done == n_frames):
                elapsed = max(time.time() - t0, 1e-6)
                rate = done / elapsed
                eta = (n_frames - done) / max(rate, 1e-6)
                print(f"[{split}][rank 0] {done}/{n_frames} ({100*done/n_frames:.1f}%) | {rate:.1f} imgs/s | ETA {eta/60:.1f}m", flush=True)

    np.save(shard_npy, out_arr)
    with open(shard_off_json, "w", encoding="utf-8") as f:
        json.dump(shard_offsets, f)

    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        # Merge shards into single tokens_k0.npy + traj_offsets.json
        total_frames = 0
        merged_offsets = {}
        shard_counts = []
        for r in range(world_size):
            off_path = os.path.join(split_out, f"shard_{r}_offsets.json")
            with open(off_path, "r", encoding="utf-8") as f:
                offs = json.load(f)
            r_count = sum(v[1] for v in offs.values())
            for traj_name, (s_idx, length) in offs.items():
                merged_offsets[traj_name] = [total_frames + s_idx, length]
            shard_counts.append(r_count)
            total_frames += r_count

        merged_npy = os.path.join(split_out, "tokens_k0.npy")
        mm = np.lib.format.open_memmap(
            merged_npy, mode="w+", dtype=np.uint16, shape=(total_frames, seq_len)
        )
        pos = 0
        for r in range(world_size):
            s_path = os.path.join(split_out, f"shard_{r}_k0.npy")
            arr = np.load(s_path, mmap_mode="r")
            assert arr.shape == (shard_counts[r], seq_len), f"Shard {r} shape mismatch: {arr.shape}"
            mm[pos : pos + shard_counts[r]] = arr
            pos += shard_counts[r]
            del arr
        mm.flush()
        del mm

        with open(os.path.join(split_out, "traj_offsets.json"), "w", encoding="utf-8") as f:
            json.dump(merged_offsets, f)

        meta = {
            "split": split,
            "id_space": "bpe",
            "resolution": 448,
            "image_seq_length": seq_len,
            "dtype": "uint16",
            "total_trajs": len(merged_offsets),
            "total_frames": total_frames,
            "tokens_file": "tokens_k0.npy",
            "offsets_file": "traj_offsets.json",
        }
        with open(merged_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # Remove shard temporaries to keep /data usage minimal
        for r in range(world_size):
            for suffix in (f"shard_{r}_k0.npy", f"shard_{r}_offsets.json"):
                p = os.path.join(split_out, suffix)
                if os.path.isfile(p):
                    os.remove(p)

        print(f"[{split}] DONE merged {total_frames} frames -> {merged_npy} ({total_frames * seq_len * 2 / 1024**3:.2f} GiB) in {(time.time()-t0)/60:.1f}m", flush=True)

    if dist.is_initialized():
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing train/, val_seen/, val_unseen/")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "val_seen", "val_unseen"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--io_workers", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=448)
    parser.add_argument("--image_seq_length", type=int, default=784)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0

    processor = AutoProcessor.from_pretrained(args.base_model_path, image_seq_length=args.image_seq_length)
    processor.image_processor.size = {"shortest_edge": args.resolution}
    processor.image_processor.crop_size = {"height": args.resolution, "width": args.resolution}
    processor.image_seq_length = args.image_seq_length

    model = AnoleforConditionalGeneration.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.model.vqmodel.config.resolution = args.resolution
    model.model.vqmodel.quantize.quant_state_dims = [
        args.resolution // 2 ** (len(model.model.vqmodel.config.channel_multiplier) - 1)
    ] * 2
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    vq_model = model.model.vqmodel.to(device).eval()
    img2bpe = model.model.img2bpe_mapping_tensor.to(device)

    def bpe_fn(img_toks):
        return img2bpe[img_toks.to(img2bpe.device)]

    # Drop LLM transformer weights to free GPU/CPU RAM while encoding
    del model.model.layers
    del model.lm_head
    del model.model.embed_tokens
    torch.cuda.empty_cache()

    os.makedirs(args.out_dir, exist_ok=True)
    for split in args.splits:
        split_dir = os.path.join(args.data_dir, split)
        _encode_split(
            split=split,
            split_dir=split_dir,
            out_dir=args.out_dir,
            vq_model=vq_model,
            bpe_fn=bpe_fn,
            processor=processor,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world_size,
            io_workers=args.io_workers,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
