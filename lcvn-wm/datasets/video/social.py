# datasets/video/social.py
"""
Social Navigation dataset for DFoT.
Supports full-trajectory sampling with single-padded Track 1 ego/world delta condition encoding.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
from omegaconf import DictConfig

from .base_video import BaseAdvancedVideoDataset


class SocialAdvancedVideoDataset(BaseAdvancedVideoDataset):
    """
    Social navigation dataset with delta condition encoding.

    Key features:
    - Samples full windows [start_frame:end_frame] (W frames -> W-1 transitions)
    - Single zero-padding [0, 0, 0, 0] prepended at frame 0 in load_cond()
    - Track 1 SE(2) ego-frame (default) or world-frame [dx, dy, dyaw, dt] computed in float64
    """

    _ALL_SPLITS = ["training", "validation", "test"]
    _SPLIT_ANCHORS = (
        "train",
        "val_seen",
        "val_unseen",
        "training",
        "validation",
        "validation_seen",
        "validation_unseen",
        "test",
    )

    def __init__(
        self,
        cfg: DictConfig,
        split: str = "training",
        current_epoch: Optional[int] = None,
    ):
        self.latent_suffix = cfg.latent.suffix
        self.window_size = cfg.n_frames
        self.action_frame = str(getattr(cfg, "action_frame", "ego"))
        if self.action_frame not in ("ego", "world"):
            raise ValueError(
                f"Unsupported action_frame={self.action_frame!r}; expected 'ego' or 'world'."
            )

        self.data_mean = None
        self.data_std = None
        if cfg.data_mean is not None:
            # Add batch dimension: [4, 1, 1] -> [1, 4, 1, 1]
            data_mean_tensor = torch.tensor(cfg.data_mean)
            data_std_tensor = torch.tensor(cfg.data_std)
            self.data_mean = data_mean_tensor.unsqueeze(0)
            self.data_std = data_std_tensor.unsqueeze(0)

        super().__init__(cfg, split, current_epoch)

    def on_before_prepare_clips(self) -> None:
        if getattr(self, "external_cond_dim", 0) > 0:
            min_len = getattr(self, "filter_min_len", self.n_frames)
            self.metadata = self.subsample(
                self.metadata,
                lambda vm: (
                    True
                    if isinstance(vm, (str, Path))
                    else (
                        vm.get("conditions", None) is not None
                        and len(vm["conditions"]) >= min_len
                        and int(vm["num_frames"]) >= min_len
                    )
                ),
                f"trajectories with missing or short conditions (< {min_len})",
            )

    def __len__(self) -> int:
        return super().__len__()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        result = super().__getitem__(idx)
        video_idx, _ = self.get_clip_location(idx)
        video_metadata = self.metadata[video_idx]
        if isinstance(video_metadata, dict) and "instruction" in video_metadata:
            result["instruction"] = video_metadata["instruction"]
        else:
            result["instruction"] = ""
        return result

    def _get_video_metadata(self, traj_idx: int) -> Dict[str, Any]:
        """Get metadata for a specific trajectory."""
        return self.metadata[traj_idx]

    def download_dataset(self) -> None:
        """Data already exists; no download needed."""
        pass

    def load_metadata(self) -> List[Dict[str, Any]]:
        """
        Load metadata and normalize keys to match BaseVideoDataset expectations.
        Supports both base format with 'video_paths'/'video_pts' and
        social format with columnar fields like 'video_path', 'num_frames', 'conditions'.
        """
        metadata_path = self.metadata_dir / f"{self.physical_split}.pt"
        metadata_dict = torch.load(metadata_path, weights_only=False)
        if "video_paths" in metadata_dict:
            return [
                {key: metadata_dict[key][i] for key in metadata_dict.keys()}
                for i in range(len(metadata_dict["video_paths"]))
            ]
        elif "video_path" in metadata_dict:
            num_samples = len(metadata_dict["video_path"])
            out = []
            for i in range(num_samples):
                raw_vp = str(metadata_dict["video_path"][i]).replace("\\", "/")
                item: Dict[str, Any] = {
                    "video_paths": Path(raw_vp),
                    "num_frames": int(metadata_dict["num_frames"][i]),
                }
                if "conditions" in metadata_dict:
                    item["conditions"] = metadata_dict["conditions"][i]
                if "scene" in metadata_dict:
                    item["scene"] = metadata_dict["scene"][i]
                if "trajectory_id" in metadata_dict:
                    item["trajectory_id"] = metadata_dict["trajectory_id"][i]
                if "instruction" in metadata_dict:
                    item["instruction"] = metadata_dict["instruction"][i]
                out.append(item)
            return out
        return []

    def video_length(self, video_metadata: Dict[str, Any]) -> int:
        if isinstance(video_metadata, (str, Path)):
            return 12
        length = int(video_metadata["num_frames"])
        if getattr(self, "external_cond_dim", 0) > 0:
            conds = video_metadata.get("conditions", None)
            if conds is None:
                return 0
            length = min(length, len(conds))
        return length

    def video_metadata_to_latent_path(self, video_metadata: Dict[str, Any]) -> Path:
        if isinstance(video_metadata, (str, Path)):
            return Path(video_metadata)

        scene = video_metadata.get("scene", None)
        traj_id = video_metadata.get("trajectory_id", None)
        if scene is None or traj_id is None:
            raise ValueError(
                "Missing 'scene' or 'trajectory_id' in metadata for latent path resolution"
            )
        return (
            self.save_dir
            / "latents"
            / self.physical_split
            / f"{scene}_{traj_id}_{self.latent_suffix}.pt"
        )

    def _resolve_video_path(self, raw_path: Any) -> Path:
        """
        Resolve portable POSIX relative paths or re-anchor stale absolute paths
        written on another machine/directory.
        """
        raw_str = str(raw_path).replace("\\", "/")
        p = Path(raw_str)
        if p.exists():
            return p

        wm_root = Path(__file__).resolve().parents[2]
        lan_root = wm_root.parent
        candidate_roots: List[Path] = []
        for root in (
            self.save_dir,
            self.metadata_dir,
            self.save_dir.parent,
            self.save_dir.parent.parent,
            self.save_dir.parent.parent.parent,
            self.save_dir.parent.parent.parent / "data" / "lcvn",
            wm_root,
            wm_root / "data" / "lcvn",
            lan_root,
            lan_root / "data" / "lcvn",
        ):
            if root not in candidate_roots:
                candidate_roots.append(root)

        if not p.is_absolute():
            for root in candidate_roots:
                cand = (root / p).resolve()
                if cand.exists():
                    return cand
        else:
            parts = p.parts
            if "data" in parts:
                data_idx = parts.index("data")
                tail_from_data = Path(*parts[data_idx:])
                for root in (
                    self.save_dir.parent.parent,
                    self.save_dir.parent.parent.parent,
                    wm_root,
                    lan_root,
                ):
                    cand = (root / tail_from_data).resolve()
                    if cand.exists():
                        return cand

            anchors = tuple(dict.fromkeys((*self._SPLIT_ANCHORS, self.physical_split)))
            for anchor in anchors:
                if anchor in parts:
                    idx = parts.index(anchor)
                    tail_from_split = Path(*parts[idx:])
                    for base in (
                        self.save_dir,
                        self.save_dir.parent,
                        wm_root / "data" / "lcvn",
                        lan_root / "data" / "lcvn",
                    ):
                        cand = (base / tail_from_split).resolve()
                        if cand.exists():
                            return cand

            for base in (
                self.save_dir / self.physical_split,
                wm_root / "data" / "lcvn" / p.parent.name,
                lan_root / "data" / "lcvn" / p.parent.name,
            ):
                cand = (base / p.name).resolve()
                if cand.exists():
                    return cand

        return p

    def load_video(
        self,
        video_metadata: Dict[str, Any],
        start_frame: int,
        end_frame: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Load frames for a trajectory (either a directory of numbered image frames
        such as 0.jpg, 1.jpg, ... or a video file).
        Returns (T, C, H, W) float32 tensor in [0, 1].
        """
        if end_frame is None:
            end_frame = self.video_length(video_metadata)

        if isinstance(video_metadata, (str, Path)):
            raw_path = video_metadata
        else:
            raw_path = video_metadata.get("video_paths", video_metadata.get("video_path"))
            if raw_path is None:
                raise ValueError(
                    f"Missing 'video_paths' / 'video_path' in video_metadata: {list(video_metadata.keys())}"
                )

        video_path = self._resolve_video_path(raw_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video path does not exist: {video_path} (raw={raw_path})")

        target_length = end_frame - start_frame
        frames = []

        if video_path.is_dir():
            image_files = list(video_path.glob("*.jpg"))
            if not image_files:
                image_files = list(video_path.glob("*.png"))
            image_files.sort(
                key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem)
            )
            if not image_files:
                raise FileNotFoundError(
                    f"No .jpg or .png frames found in trajectory directory: {video_path}"
                )
            for img_path in image_files[start_frame:end_frame]:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    raise RuntimeError(f"Failed to read image frame: {img_path}")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                arr = frame.astype(np.float32) / 255.0
                arr = np.transpose(arr, (2, 0, 1))
                frames.append(torch.from_numpy(arr))
        else:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Failed to open video file: {video_path}")
            for i in range(start_frame, end_frame):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                arr = frame.astype(np.float32) / 255.0
                arr = np.transpose(arr, (2, 0, 1))
                frames.append(torch.from_numpy(arr))
            cap.release()

        current_length = len(frames)
        if current_length == 0:
            raise RuntimeError(
                f"Loaded 0 frames from {video_path} for range [{start_frame}, {end_frame})"
            )

        if current_length < target_length:
            missing_count = target_length - current_length
            last_frame = frames[-1]
            for _ in range(missing_count):
                frames.append(last_frame.clone())

        return torch.stack(frames, dim=0)

    def load_data(
        self, video_metadata: Dict[str, Any], start_frame: int, end_frame: int
    ) -> torch.Tensor:
        return super().load_latent(video_metadata, start_frame, end_frame)

    def load_cond(
        self, video_metadata: Dict[str, Any], start_frame: int, end_frame: int
    ) -> torch.Tensor:
        """Load and process W-frame conditions with single front zero-padding."""
        if isinstance(video_metadata, (str, Path)):
            steps = end_frame - start_frame
            return torch.zeros(steps, 4, dtype=torch.float32)

        original_conditions = video_metadata["conditions"]
        if start_frame < 0 or end_frame > len(original_conditions) or end_frame <= start_frame:
            raise IndexError(
                f"Condition index out of bounds: [{start_frame}:{end_frame}], "
                f"len(conditions)={len(original_conditions)}"
            )

        selected_conditions = original_conditions[start_frame:end_frame]
        delta_cond = self._compute_delta_conditions(selected_conditions)
        zero_padding = torch.zeros(1, 4, dtype=delta_cond.dtype)
        return torch.cat([zero_padding, delta_cond], dim=0)

    def _compute_delta_conditions(self, conditions: torch.Tensor) -> torch.Tensor:
        """
        Compute W-1 transition delta conditions [dx, dy, dyaw, dt] in float64
        with no internal zero-padding.
        """
        conditions_f64 = torch.as_tensor(conditions, dtype=torch.float64)
        if conditions_f64.shape[0] <= 1:
            return torch.empty((0, 4), dtype=torch.float32)

        positions = conditions_f64[:, :3]
        quaternions = conditions_f64[:, 3:7]

        dx_world = positions[1:, 0] - positions[:-1, 0]
        dy_world = positions[1:, 1] - positions[:-1, 1]
        yaw = self._quaternion_to_yaw(quaternions)

        if self.action_frame == "ego":
            yaw_prev = yaw[:-1]
            cos_yaw = torch.cos(yaw_prev)
            sin_yaw = torch.sin(yaw_prev)
            dx = cos_yaw * dx_world + sin_yaw * dy_world
            dy = -sin_yaw * dx_world + cos_yaw * dy_world
        else:
            dx = dx_world
            dy = dy_world

        dyaw_raw = yaw[1:] - yaw[:-1]
        dyaw = torch.atan2(torch.sin(dyaw_raw), torch.cos(dyaw_raw))
        dt = torch.full_like(dx, 0.1)

        return torch.stack([dx, dy, dyaw, dt], dim=-1).to(dtype=torch.float32)

    def _quaternion_to_yaw(self, quaternions: torch.Tensor) -> torch.Tensor:
        """Convert quaternions (qw, qx, qy, qz) to yaw angle."""
        qw, qx, qy, qz = (
            quaternions[:, 0],
            quaternions[:, 1],
            quaternions[:, 2],
            quaternions[:, 3],
        )
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        return torch.atan2(siny_cosp, cosy_cosp)
