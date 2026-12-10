import warnings
import torch
from typing import List, Tuple


def split_token_sequence(
    tokens: torch.LongTensor,
    image_seq_length: int,
    boi: int,
    eoi: int,
    max_length: int,
    pad_token_id: int,
) -> dict:
    """
    Split a sequence of tokens into text and image segments.
    Tolerates empty text segments and truncated image segments safely.
    """
    batch_size, _ = tokens.shape
    assert batch_size == 1, "Batch size must be 1"

    device = tokens.device
    tokens = tokens[0].to(device)
    segments: List[Tuple[str, torch.LongTensor]] = []
    current_segment = []
    in_image_seg = False

    for token in tokens:
        if token == boi:
            if current_segment:
                segments.append(("text_seg", torch.tensor(current_segment, dtype=tokens.dtype, device=device).reshape(1, -1)))
                current_segment = []
            in_image_seg = True
        elif token == eoi and in_image_seg:
            segments.append(("image_seg", torch.tensor(current_segment, dtype=tokens.dtype, device=device).reshape(1, -1)))
            current_segment = []
            in_image_seg = False
        else:
            current_segment.append(token)

    if current_segment:
        if in_image_seg:
            segments.append(("image_seg", torch.tensor(current_segment, dtype=tokens.dtype, device=device).reshape(1, -1)))
        else:
            segments.append(("text_seg", torch.tensor(current_segment, dtype=tokens.dtype, device=device).reshape(1, -1)))

    generated_imgs = []
    generated_texts = []
    for seg_type, seg_tokens in segments:
        if seg_type == "image_seg":
            if seg_tokens.shape[1] == image_seq_length:
                generated_imgs.append(seg_tokens)
            else:
                warnings.warn(
                    f"Skipping truncated/malformed image segment of length {seg_tokens.shape[1]} (expected {image_seq_length})."
                )
        else:
            generated_texts.append(seg_tokens.view(-1))

    if generated_texts:
        text_tokens = torch.cat(generated_texts)
    else:
        text_tokens = torch.empty((0,), dtype=tokens.dtype, device=device)

    if max_length > text_tokens.shape[-1]:
        pad_len = max_length - text_tokens.shape[-1]
        text_tokens = torch.cat(
            (text_tokens, torch.full((pad_len,), fill_value=pad_token_id, dtype=tokens.dtype, device=device))
        ).unsqueeze(0)
    elif max_length < text_tokens.shape[-1]:
        text_tokens = text_tokens.unsqueeze(0)[:, :max_length]
    else:
        text_tokens = text_tokens.unsqueeze(0)

    return {
        "texts": text_tokens,
        "images": generated_imgs if len(generated_imgs) != 0 else None,
    }
