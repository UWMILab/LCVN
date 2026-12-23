import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional
import re

from lcvn_ac.datasets.utils.episode_utils import load_dataset_statistics
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.trainer.supporters import CombinedLoader
from torch.utils.data import DataLoader
import torchvision
from lcvn_ac.utils.nn_utils import transpose_collate_wm, transpose_collate_ag
import pickle

logger = logging.getLogger(__name__)
DEFAULT_TRANSFORM = OmegaConf.create({"train": None, "val": None})


class FlatFeatureStore(Mapping):
    """Zero-copy read-only mmap store returning per-frame dicts identical to cached_feats.pkl."""

    def __init__(self, flat_dir: Path):
        self.flat_dir = Path(flat_dir)
        self.vae_latents = np.load(self.flat_dir / "vae_latents.npy", mmap_mode="r")
        self.rel_actions = np.load(self.flat_dir / "rel_actions.npy", mmap_mode="r")
        self.reset = np.load(self.flat_dir / "reset.npy", mmap_mode="r")
        self.discrete_action = np.load(self.flat_dir / "discrete_action.npy", mmap_mode="r")
        yaw_path = self.flat_dir / "yaw.npy"
        self.yaw = np.load(yaw_path, mmap_mode="r") if yaw_path.is_file() else None
        self._length = int(self.vae_latents.shape[0])

    def __len__(self) -> int:
        return self._length

    def __iter__(self):
        return iter(range(self._length))

    def __contains__(self, key) -> bool:
        return isinstance(key, (int, np.integer)) and 0 <= int(key) < self._length

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        i = int(idx)
        item = {
            "vae_latent": np.array(self.vae_latents[i], copy=False),
            "rel_actions": np.array(self.rel_actions[i], copy=False),
            "reset": np.array(self.reset[i], copy=False),
            "discrete_action": np.array(self.discrete_action[i], copy=False),
        }
        if self.yaw is not None:
            item["yaw"] = np.array(self.yaw[i], copy=False)
        return item


class LcvnDataModule(pl.LightningDataModule):
    def __init__(
        self,
        datasets: DictConfig,
        training_repo_root: Optional[Path] = None,
        root_data_dir: str = "datasets/task_D_D",
        train_split_name: str = "training",
        val_split_name: str = "validation",
        transforms: DictConfig = DEFAULT_TRANSFORM,
        batch_sampler: DictConfig = None,
        shuffle_val: bool = False,
        load_feats: bool = False,
        **kwargs: Dict,
    ):
        super().__init__()
        self.datasets_cfg = datasets
        self.train_datasets = None
        self.val_datasets = None
        root_data_path = Path(root_data_dir)
        if not root_data_path.is_absolute():
            base_root = Path(training_repo_root) if training_repo_root is not None else Path(__file__).resolve().parents[2]
            root_data_path = (base_root / root_data_path).resolve()
        self.train_split_name = train_split_name
        self.val_split_name = val_split_name
        self.training_dir = root_data_path / self.train_split_name
        self.val_dir = root_data_path / self.val_split_name
        self.shuffle_val = shuffle_val
        self.modalities: List[str] = []
        self.transforms = transforms
        self.batch_sampler = batch_sampler
        self.load_feats = load_feats

    def prepare_data(self, *args, **kwargs):
        # check if files already exist
        print("[LcvnDataModule] prepare_data: start", flush=True)
        dataset_exist = (
            (self.training_dir / "cached_feats_flat").is_dir()
            or np.any([len(list(self.training_dir.glob(extension))) for extension in ["*.npz", "*.pkl", "*.pt"]])
        )

        # download and unpack images
        if not dataset_exist:
            logger.error(
                f"""No dataset found in {Path(self.training_dir).parent}.
                Please make sure you set the correct dataset path.
                For information how to download one of the CALVIN datasets, please visit
                https://github.com/mees/calvin/tree/main/dataset"""
            )
            exit()
        print("[LcvnDataModule] prepare_data: done", flush=True)

    def setup(self, stage=None):
        print("[LcvnDataModule] setup: start", flush=True)
        transforms = load_dataset_statistics(self.training_dir, self.val_dir, self.transforms)

        self.train_transforms = {
            cam: [hydra.utils.instantiate(transform) for transform in transforms.train[cam]] for cam in transforms.train
        }

        self.val_transforms = {
            cam: [hydra.utils.instantiate(transform) for transform in transforms.val[cam]] for cam in transforms.val
        }
        self.train_transforms = {key: torchvision.transforms.Compose(val) for key, val in self.train_transforms.items()}
        self.val_transforms = {key: torchvision.transforms.Compose(val) for key, val in self.val_transforms.items()}
        self.train_datasets, self.val_datasets = {}, {}

        if self.load_feats:
            print("[LcvnDataModule] setup: loading cached features", flush=True)
            train_features = self.load_latent_dataset(self.training_dir / "cached_feats.pkl")
            val_features = self.load_latent_dataset(self.val_dir / "cached_feats.pkl")
            print("[LcvnDataModule] setup: cached features loaded", flush=True)
            # train_features = self.load_latent_dataset(self.training_dir)
            # val_features = self.load_latent_dataset(self.val_dir)

        for _, dataset in self.datasets_cfg.items():
            train_dataset = hydra.utils.instantiate(
                dataset, datasets_dir=self.training_dir, transforms=self.train_transforms
            )
            val_dataset = hydra.utils.instantiate(dataset, datasets_dir=self.val_dir, transforms=self.val_transforms)

            if self.load_feats:
                train_dataset.setup_features(train_features)
                val_dataset.setup_features(val_features)

            key = dataset.key
            self.train_datasets[key] = train_dataset
            self.val_datasets[key] = val_dataset
            self.modalities.append(key)

        # Optional fast setup: skip heavy full-dataset action scanning
        skip_scan = os.environ.get("LCVN_AC_SKIP_ACTION_SCAN", "0") == "1"
        if skip_scan:
            print("[LcvnDataModule] setup: skip action scan due to LCVN_AC_SKIP_ACTION_SCAN=1", flush=True)
        else:
            print("[LcvnDataModule] setup: scanning actions (may take time)...", flush=True)
            fast_scan = os.environ.get("LCVN_AC_ACTION_SCAN_FAST", "1") == "1"
            sample_count = int(os.environ.get("LCVN_AC_ACTION_SAMPLE_COUNT", "20000"))
            actions = [0, 0, 0, 0]
            for key, dataset in self.train_datasets.items():
                # Prefer fast path when cached features are available
                if fast_scan and hasattr(dataset, "features") and isinstance(dataset.features, FlatFeatureStore):
                    arr = np.asarray(dataset.features.discrete_action[:sample_count]).flatten()
                    for vi in arr:
                        if 0 <= int(vi) < len(actions):
                            actions[int(vi)] += 1
                elif fast_scan and hasattr(dataset, "features") and isinstance(dataset.features, dict):
                    scanned = 0
                    for _, item in dataset.features.items():
                        da = item.get("discrete_action", None)
                        if da is not None:
                            try:
                                arr = np.asarray(da).flatten()
                                for v in arr:
                                    vi = int(v)
                                    if 0 <= vi < len(actions):
                                        actions[vi] += 1
                            except Exception:
                                pass
                        scanned += 1
                        if scanned % 5000 == 0:
                            print(f"[LcvnDataModule] setup: fast scanned {scanned} frames for '{key}'", flush=True)
                        if scanned >= sample_count:
                            break
                else:
                    # Fallback: sample episodes via __getitem__ with stride to reduce workload
                    total = len(dataset)
                    if total == 0:
                        continue
                    stride = max(total // max(sample_count, 1), 1)
                    scanned = 0
                    for idx in range(0, total, stride):
                        episode = dataset[idx]
                        da = episode.get("discrete_action", [])
                        try:
                            arr = np.asarray(da).flatten()
                            for v in arr:
                                vi = int(v)
                                if 0 <= vi < len(actions):
                                    actions[vi] += 1
                        except Exception:
                            pass
                        scanned += 1
                        if scanned % 1000 == 0:
                            print(f"[LcvnDataModule] setup: scanned {scanned} sampled episodes for '{key}' (stride={stride})", flush=True)
                        if scanned >= sample_count:
                            break
            print(f"Actions: {actions}", flush=True)
        print("[LcvnDataModule] setup: done", flush=True)
        
        

    def train_dataloader(self):
        if self.load_feats:
            collate = transpose_collate_ag
        else:
            collate = transpose_collate_wm
        if self.batch_sampler == {}:
            return {
                key: DataLoader(
                    dataset,
                    batch_size=dataset.batch_size,
                    num_workers=dataset.num_workers,
                    pin_memory=False,
                    collate_fn=collate,
                    persistent_workers=False,
                )
                for key, dataset in self.train_datasets.items()
            }
        else:
            dataloaders = {}
            for key, dataset in self.train_datasets.items():
                dataset_length = len(dataset)
                print(f"Dataset '{key}' has {dataset_length} items.")  # Or use another form of logging if preferred

                self.batch_sampler.data_size = dataset_length
                batch_sampler = hydra.utils.instantiate(self.batch_sampler)

                dataloader = DataLoader(
                    dataset,
                    batch_sampler=batch_sampler,
                    num_workers=dataset.num_workers,
                    pin_memory=False,
                    collate_fn=collate,
                    persistent_workers=False,
                )
                dataloaders[key] = dataloader
            return dataloaders

    def val_dataloader(self):
        if self.load_feats:
            collate = transpose_collate_ag
        else:
            collate = transpose_collate_wm
        if self.batch_sampler == {}:
            val_dataloaders = {
                key: DataLoader(
                    dataset,
                    batch_size=dataset.batch_size,
                    num_workers=dataset.num_workers,
                    pin_memory=False,
                    shuffle=self.shuffle_val,
                    collate_fn=collate,
                    persistent_workers=False,
                )
                for key, dataset in self.val_datasets.items()
            }
            combined_val_loaders = CombinedLoader(val_dataloaders, "max_size_cycle")
            return combined_val_loaders
        else:
            val_dataloaders = {}
            for key, dataset in self.val_datasets.items():
                dataset_length = len(dataset)
                print(f"Dataset '{key}' has {dataset_length} items.")
                self.batch_sampler.data_size = dataset_length
                batch_sampler = hydra.utils.instantiate(self.batch_sampler)

                dataloader = DataLoader(
                    dataset,
                    batch_sampler=batch_sampler,
                    num_workers=dataset.num_workers,
                    pin_memory=False,
                    shuffle=self.shuffle_val,
                    collate_fn=collate,
                    persistent_workers=False,
                )

                val_dataloaders[key] = dataloader

            combined_val_loaders = CombinedLoader(val_dataloaders, "max_size_cycle")
            return combined_val_loaders

    def load_latent_dataset(self, features_path):
        flat_dir = Path(features_path).parent / "cached_feats_flat"
        if flat_dir.is_dir() and (flat_dir / "vae_latents.npy").is_file():
            logger.info(f"Loading mmap flat features from {flat_dir}...")
            return FlatFeatureStore(flat_dir)
        if features_path.is_file():
            logger.info("Loading preloaded features from cache...")
            with open(str(features_path), "rb") as f:
                return pickle.load(f)
        raise ValueError(f"Cached features not found at {flat_dir} or {features_path}.")

    def _extract_id_from_filename(self, filename):
        """Helper function to extract numeric ID from episode filename."""
        # Assumes filenames like 'episode_0502388.npz', 'episode_123.npz' etc.
        match = re.search(r'episode_(\d+)\.npz', filename)
        # Return the integer ID if found, otherwise None
        return int(match.group(1)) if match else None
