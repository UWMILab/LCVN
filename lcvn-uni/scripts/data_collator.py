from typing import Any, Dict, List, Mapping, NewType
from collections.abc import Mapping as MappingABC
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from torchvision.transforms.functional import pil_to_tensor

InputDataClass = NewType("InputDataClass", Any)


def customize_data_collator(features: List[InputDataClass], pad_token_id: int = 0) -> Dict[str, Any]:
    import torch

    if not features or len(features) == 0:
        return {}

    features = [f for f in features if f is not None]
    if not features:
        return {}

    if not isinstance(features[0], (dict, MappingABC)) and hasattr(features[0], '__dict__'):
        features = [vars(f) for f in features if hasattr(f, '__dict__')]

    if not features or features[0] is None:
        return {}

    first = features[0]
    if not isinstance(first, (dict, MappingABC)):
        return {}

    batch = {}

    if "label" in first and first["label"] is not None:
        label = first["label"].item() if isinstance(first["label"], torch.Tensor) else first["label"]
        dtype = torch.long if isinstance(label, int) else torch.float
        batch["labels"] = torch.tensor([f["label"] for f in features], dtype=dtype)
    elif "label_ids" in first and first["label_ids"] is not None:
        if isinstance(first["label_ids"], torch.Tensor):
            batch["labels"] = torch.stack([f["label_ids"] for f in features])
        else:
            dtype = torch.long if isinstance(first["label_ids"][0], int) else torch.float
            batch["labels"] = torch.tensor([f["label_ids"] for f in features], dtype=dtype)
    elif "labels" in first and first["labels"] is not None and isinstance(first["labels"], torch.Tensor):
        tensors = [f["labels"].squeeze(0) if f["labels"].dim() > 1 and f["labels"].shape[0] == 1 else f["labels"] for f in features]
        batch["labels"] = pad_sequence(tensors, batch_first=True, padding_value=-100)

    for k, v in first.items():
        if k in ("pixel_values",):
            if len(v.shape) == 4:
                batch[k] = torch.stack([f[k].squeeze() for f in features])
            else:
                batch[k] = torch.stack([f[k] for f in features])
        elif k not in ("label", "label_ids", "labels") and v is not None:
            if isinstance(v, torch.Tensor):
                tensors = [f[k].squeeze(0) if f[k].dim() > 1 and f[k].shape[0] == 1 else f[k] for f in features]
                pad_val = pad_token_id if k == "input_ids" else 0
                batch[k] = pad_sequence(tensors, batch_first=True, padding_value=pad_val)
            elif isinstance(v, np.ndarray):
                batch[k] = torch.tensor(np.stack([f[k] for f in features]))
            elif hasattr(v, "im"):
                batch_list = []
                for f in features:
                    temp = pil_to_tensor(f[k])
                    batch_list.append(temp.div(255))
                batch[k] = torch.stack(batch_list)
            elif k == "ranges":
                batch[k] = [f[k] for f in features]
            else:
                batch[k] = torch.tensor([f[k] for f in features])

    return batch
