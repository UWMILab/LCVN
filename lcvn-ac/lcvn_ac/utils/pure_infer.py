"""Thin import shim forwarding to canonical lcvn-wm/pure_infer.py."""

import importlib.util
import sys
from pathlib import Path

_WM_PURE_INFER = Path(__file__).resolve().parents[3] / "lcvn-wm" / "pure_infer.py"
if not _WM_PURE_INFER.is_file():
    raise ImportError(f"Canonical pure_infer.py not found at {_WM_PURE_INFER}")

_existing = sys.modules.get("pure_infer")
_existing_file = getattr(_existing, "__file__", None) if _existing is not None else None
if _existing is not None and _existing_file is not None and Path(_existing_file).resolve() == _WM_PURE_INFER.resolve():
    _mod = _existing
else:
    _spec = importlib.util.spec_from_file_location("_lcvn_wm_pure_infer", str(_WM_PURE_INFER))
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Failed to load module spec from {_WM_PURE_INFER}")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["_lcvn_wm_pure_infer"] = _mod
    sys.modules.setdefault("pure_infer", _mod)
    _spec.loader.exec_module(_mod)

LDiTPureInference = _mod.LDiTPureInference
create_inferencer = _mod.create_inferencer
_infer_language_cfg_from_state_dict = _mod._infer_language_cfg_from_state_dict
_strip_state_dict_key = _mod._strip_state_dict_key

__all__ = [
    "LDiTPureInference",
    "create_inferencer",
    "_infer_language_cfg_from_state_dict",
    "_strip_state_dict_key",
]
