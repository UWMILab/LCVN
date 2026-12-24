import copy
import json
import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class _VQTokenCache:
    """Memory-mapped read-only lookup for pre-encoded uint16 BPE image tokens."""

    def __init__(self, cache_dir: str, expected_splits=None):
        self.cache_dir = cache_dir
        self._split_data = {}
        self._traj_to_split = {}
        candidates = expected_splits or ["train", "val_seen", "val_unseen"]
        for split in candidates:
            sdir = os.path.join(cache_dir, split)
            meta_path = os.path.join(sdir, "meta.json")
            if not os.path.isfile(meta_path):
                continue
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("id_space") != "bpe":
                raise ValueError(f"Unsupported VQ cache id_space in {meta_path}: {meta.get('id_space')}")
            tokens_path = os.path.join(sdir, meta["tokens_file"])
            offsets_path = os.path.join(sdir, meta["offsets_file"])
            with open(offsets_path, "r", encoding="utf-8") as f:
                offsets = json.load(f)
            self._split_data[split] = {
                "tokens_path": tokens_path,
                "offsets": offsets,
                "image_seq_length": int(meta["image_seq_length"]),
                "mm": None,  # Lazily opened per worker process after fork
            }
            for traj_name in offsets:
                self._traj_to_split[(split, traj_name)] = split

    def _get_mm(self, split: str):
        entry = self._split_data[split]
        if entry["mm"] is None:
            entry["mm"] = np.load(entry["tokens_path"], mmap_mode="r")
        return entry["mm"]

    def __getstate__(self):
        # Ensure numpy memmaps are not pickled across DataLoader workers
        state = self.__dict__.copy()
        new_sd = {}
        for split, entry in state["_split_data"].items():
            ec = dict(entry)
            ec["mm"] = None
            new_sd[split] = ec
        state["_split_data"] = new_sd
        return state

    def lookup(self, img_path: str) -> torch.Tensor:
        norm = img_path.replace("\\", "/")
        parts = norm.split("/")
        if len(parts) < 3:
            raise KeyError(f"Cannot parse split/traj/frame from path: {img_path}")
        frame_file = parts[-1]
        traj_name = parts[-2]
        split_hint = parts[-3]
        frame_idx = int(os.path.splitext(frame_file)[0])

        split = split_hint if (split_hint in self._split_data and traj_name in self._split_data[split_hint]["offsets"]) else None
        if split is None:
            for cand in self._split_data:
                if traj_name in self._split_data[cand]["offsets"]:
                    split = cand
                    break
        if split is None:
            raise KeyError(f"Trajectory '{traj_name}' (hint='{split_hint}') not found in VQ cache {self.cache_dir}")

        start_row, num_frames = self._split_data[split]["offsets"][traj_name]
        if frame_idx < 0 or frame_idx >= num_frames:
            raise IndexError(f"Frame index {frame_idx} out of bounds for {split}/{traj_name} (len={num_frames})")
        mm = self._get_mm(split)
        row = np.array(mm[start_row + frame_idx], dtype=np.int64, copy=True)
        return torch.from_numpy(row)


class InterleaveAnoleTokenizedDataset(Dataset):
    def __init__(
        self,
        dataset,
        model,
        processor,
        split,
        input_max_length,
        label_max_length,
        input_format,
        augment_max_k=8,
        vq_cache_dir=None,
        dynamic_padding=False,
        **kwargs,
    ):
        self.split = split
        self.dataset = dataset

        self.input_max_length = input_max_length
        self.label_max_length = label_max_length
        self.augment_max_k = augment_max_k
        self.vq_cache_dir = vq_cache_dir
        self.dynamic_padding = bool(dynamic_padding)

        self.processor = processor
        self.label_processor = copy.deepcopy(self.processor)
        self.label_processor.tokenizer.padding_side = "right"
        self.processor.tokenizer.padding_side = "left"

        self.image_token_id = int(model.config.image_token_id)
        self.pad_token_id = int(processor.tokenizer.pad_token_id)
        self.image_seq_length = int(getattr(processor, "image_seq_length", 784))

        # Precompute exact Chameleon placeholder string for zero-PIL fast tokenization
        tok = processor.tokenizer
        boi_tok = tok.convert_ids_to_tokens(int(model.config.boi_token_id))
        eoi_tok = tok.convert_ids_to_tokens(int(model.config.eoi_token_id))
        img_tok = tok.convert_ids_to_tokens(self.image_token_id)
        self._img_placeholder = boi_tok + (img_tok * self.image_seq_length) + eoi_tok
        sep_id = tok.convert_tokens_to_ids("<reserved08706>")
        unk_id = getattr(tok, "unk_token_id", None)
        self._sep_token_id = int(sep_id) if (isinstance(sep_id, int) and sep_id != unk_id) else 8710  # <reserved08706> appended by ChameleonProcessor after text

        if self.vq_cache_dir:
            # Do NOT retain a CUDA model reference when using pre-encoded VQ cache,
            # so PyTorch DataLoader workers (num_workers > 0) fork safely.
            self.model = None
            self.vq_cache = _VQTokenCache(self.vq_cache_dir)
        else:
            self.model = model
            self.vq_cache = None

    def __len__(self):
        return len(self.dataset)

    def _base_model(self):
        # Supports both PeftModel (lora_model.model.model) and bare Anole model
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model"):
            return self.model.base_model.model.model
        return self.model.model

    def _fast_tokenize_text_with_img_placeholders(self, text: str, num_images: int, is_label: bool):
        expanded = text.replace("<image>", self._img_placeholder)
        enc = self.label_processor.tokenizer(
            [expanded],
            padding=False,
            return_tensors="pt",
        )
        ids = enc["input_ids"]
        attn = enc["attention_mask"]
        # Match ChameleonProcessor trailing <reserved08706> separator on both inputs and labels
        if ids.shape[1] == 0 or int(ids[0, -1]) != self._sep_token_id:
            sep = torch.tensor([[self._sep_token_id]], dtype=ids.dtype)
            one = torch.tensor([[1]], dtype=attn.dtype)
            ids = torch.cat([ids, sep], dim=1)
            attn = torch.cat([attn, one], dim=1)
        if is_label:
            # Omit <s> starting token
            ids = ids[:, 1:]
            attn = attn[:, 1:]
        return {"input_ids": ids, "attention_mask": attn}

    def _fill_cached_img_tokens(self, input_ids: torch.Tensor, img_paths):
        if not img_paths:
            return
        mask = input_ids == self.image_token_id
        img_toks = torch.cat([self.vq_cache.lookup(p) for p in img_paths], dim=0)
        expected_length = int(mask.sum())
        if img_toks.shape[0] != expected_length:
            raise ValueError(
                f"Cached VQ token count mismatch: got {img_toks.shape[0]}, expected {expected_length} for {img_paths}"
            )
        input_ids[mask] = img_toks

    def _read_row_no_images(self, idx):
        # Zero-PIL O(1) PyArrow lookup when backed by HF datasets
        if hasattr(self.dataset, "data"):
            tbl = self.dataset.data
            if hasattr(self.dataset, "_indices") and self.dataset._indices is not None:
                arrow_idx = int(self.dataset._indices[idx].as_py())
            else:
                arrow_idx = int(idx)
            return (
                tbl.column("input_text")[arrow_idx].as_py(),
                tbl.column("label_text")[arrow_idx].as_py(),
                tbl.column("input_img_paths")[arrow_idx].as_py(),
                tbl.column("label_img_paths")[arrow_idx].as_py(),
            )
        item = self.dataset[idx]
        return item["input_text"], item["label_text"], item["input_img_paths"], item["label_img_paths"]

    def _getitem_cached(self, idx):
        raw_in_text, raw_lbl_text, in_paths, lbl_paths = self._read_row_no_images(idx)

        if self.split in ["train"]:
            tok_in = self._fast_tokenize_text_with_img_placeholders(raw_in_text, len(in_paths), is_label=False)
            tok_lbl = self._fast_tokenize_text_with_img_placeholders(raw_lbl_text, len(lbl_paths), is_label=True)

            self._fill_cached_img_tokens(tok_in["input_ids"], in_paths)
            self._fill_cached_img_tokens(tok_lbl["input_ids"], lbl_paths)

            if self.dynamic_padding:
                label_ids = torch.cat(
                    (torch.full(tok_in["input_ids"].shape, -100, dtype=torch.long), tok_lbl["input_ids"]), dim=1
                )
                label_ids[label_ids == self.pad_token_id] = -100
                input_ids = torch.cat((tok_in["input_ids"], tok_lbl["input_ids"]), dim=1)
                attention_mask = torch.cat((tok_in["attention_mask"], tok_lbl["attention_mask"]), dim=1)
                return {
                    "input_ids": input_ids.squeeze(0),
                    "attention_mask": attention_mask.squeeze(0),
                    "labels": label_ids.squeeze(0),
                }

            # Fixed max_length mode (left-pad input, right-pad label)
            in_ids, in_attn = tok_in["input_ids"], tok_in["attention_mask"]
            lbl_ids, lbl_attn = tok_lbl["input_ids"], tok_lbl["attention_mask"]
            if in_ids.shape[1] < self.input_max_length:
                pad_n = self.input_max_length - in_ids.shape[1]
                in_ids = torch.cat([torch.full((1, pad_n), self.pad_token_id, dtype=in_ids.dtype), in_ids], dim=1)
                in_attn = torch.cat([torch.zeros((1, pad_n), dtype=in_attn.dtype), in_attn], dim=1)
            if lbl_ids.shape[1] < self.label_max_length - 1:
                pad_n = (self.label_max_length - 1) - lbl_ids.shape[1]
                lbl_ids = torch.cat([lbl_ids, torch.full((1, pad_n), self.pad_token_id, dtype=lbl_ids.dtype)], dim=1)
                lbl_attn = torch.cat([lbl_attn, torch.zeros((1, pad_n), dtype=lbl_attn.dtype)], dim=1)

            label_ids = torch.cat((torch.full(in_ids.shape, -100, dtype=torch.long), lbl_ids), dim=1)
            label_ids[label_ids == self.pad_token_id] = -100
            return {
                "input_ids": torch.cat((in_ids, lbl_ids), dim=1),
                "attention_mask": torch.cat((in_attn, lbl_attn), dim=1),
                "labels": label_ids,
            }

        tok_in = self._fast_tokenize_text_with_img_placeholders(raw_in_text, len(in_paths), is_label=False)
        self._fill_cached_img_tokens(tok_in["input_ids"], in_paths)
        if not self.dynamic_padding and tok_in["input_ids"].shape[1] < self.input_max_length:
            pad_n = self.input_max_length - tok_in["input_ids"].shape[1]
            tok_in["input_ids"] = torch.cat(
                [torch.full((1, pad_n), self.pad_token_id, dtype=tok_in["input_ids"].dtype), tok_in["input_ids"]], dim=1
            )
            tok_in["attention_mask"] = torch.cat(
                [torch.zeros((1, pad_n), dtype=tok_in["attention_mask"].dtype), tok_in["attention_mask"]], dim=1
            )
        return tok_in

    def __getitem__(self, idx):
        if self.vq_cache is not None:
            return self._getitem_cached(idx)

        item = self.dataset[idx]

        input_text = item['input_text']
        input_imgs = [img.convert("RGB") for img in item['input_imgs']] if item['input_imgs'] else []
        label_text = item['label_text']
        label_imgs = [img.convert("RGB") for img in item['label_imgs']] if item['label_imgs'] else []

        if self.split in ['train']:
            if self.augment_max_k > 0 and input_imgs:
                input_imgs = [self.augment_image(img, random.randint(0, self.augment_max_k)) for img in input_imgs]

            tokenized_input = self.processor(
                [input_text],
                images=input_imgs if input_imgs else None,
                padding=False if self.dynamic_padding else "max_length",
                return_tensors="pt",
                max_length=None if self.dynamic_padding else self.input_max_length,
            )

            tokenized_label = self.label_processor(
                [label_text],
                images=label_imgs if label_imgs else None,
                padding=False if self.dynamic_padding else "max_length",
                return_tensors="pt",
                max_length=None if self.dynamic_padding else self.label_max_length,
            )
            tokenized_label = {
                k: v[:, 1:] if k in ['input_ids', 'attention_mask'] else v
                for k, v in tokenized_label.items()
            }  # omit <s> starting token

            base = self._base_model()
            with torch.no_grad():
                if label_imgs:
                    mask = tokenized_label['input_ids'] == self.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_label['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_label['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in label: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_label['input_ids'][mask] = img_tokens

                if input_imgs:
                    mask = tokenized_input['input_ids'] == self.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_input['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_input['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in input: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_input['input_ids'][mask] = img_tokens
                    _ = tokenized_input.pop("pixel_values")

            label_ids = torch.cat(
                (torch.full(tokenized_input['input_ids'].shape, -100), tokenized_label['input_ids']), 1
            )
            label_ids[label_ids == self.pad_token_id] = -100

            tokenized_input['input_ids'] = torch.cat(
                (tokenized_input['input_ids'], tokenized_label['input_ids']), 1
            )
            tokenized_input['attention_mask'] = torch.cat(
                [tokenized_input.pop('attention_mask'), tokenized_label["attention_mask"]], 1
            )

            return {
                **tokenized_input,
                "labels": label_ids,
            }

        else:
            tokenized_input = self.processor(
                text=input_text,
                images=input_imgs if input_imgs else None,
                padding="max_length",
                return_tensors="pt",
                max_length=self.input_max_length,
            )

            if input_imgs:
                base = self._base_model()
                with torch.no_grad():
                    mask = tokenized_input['input_ids'] == self.image_token_id
                    img_tokens = base.get_image_tokens(
                        tokenized_input['pixel_values'].to(self.model.device).to(torch.bfloat16)
                    ).to(torch.int64).to(tokenized_input['input_ids'].device).reshape(-1)
                    expected_length = mask.sum()
                    if img_tokens.shape[0] != expected_length:
                        print(f"Shape mismatch in eval input: img_tokens={img_tokens.shape}, expected={expected_length}")
                        img_tokens = img_tokens[:expected_length]
                    tokenized_input['input_ids'][mask] = img_tokens
                    tokenized_input.pop("pixel_values", None)

            return {
                **tokenized_input,
            }

    @torch.no_grad()
    def augment_image(self, reconstructed_img, k):
        base = self._base_model()
        for _ in range(k):
            tokenized_image = self.processor(
                text="<image>",
                images=reconstructed_img,
                return_tensors='pt',
            )['pixel_values'].to(torch.bfloat16).to(self.model.device)
            img_tokens = base.get_image_tokens(tokenized_image)
            reconstructed_img_pixels = base.decode_image_tokens(img_tokens)
            reconstructed_img = self.processor.postprocess_pixel_values(reconstructed_img_pixels).squeeze()
            reconstructed_img = Image.fromarray(reconstructed_img.permute(1, 2, 0).detach().cpu().numpy())
        return reconstructed_img
