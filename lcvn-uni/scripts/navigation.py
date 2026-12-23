import os
import pickle
import random
import sys
import numpy as np
import numpy.core as _np_core

# Compatibility shim for trajectories pickled with NumPy 2.x (`numpy._core.*`) under NumPy 1.24.x
sys.modules.setdefault("numpy._core", _np_core)
for _sub in ("numeric", "multiarray", "_multiarray_umath", "umath", "fromnumeric", "shape_base", "arrayprint"):
    try:
        sys.modules.setdefault(f"numpy._core.{_sub}", __import__(f"numpy.core.{_sub}", fromlist=[_sub]))
    except ImportError:
        pass


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)
import datasets
from scripts.prompt_builder import build_instruction_prompt

from scripts.action_utils import (
    calculate_action_delta,
    action_to_text,
    get_dataset_ranges_by_path,
    world_to_ego_delta,
)


class NavigationConfig(datasets.BuilderConfig):
    def __init__(self, tasks, modes, data_dir, val_split="val_seen", version="2.0.0", **kwargs):
        super(NavigationConfig, self).__init__(version=version, **kwargs)
        self.tasks = tasks
        self.modes = modes
        self.data_dir = data_dir
        self.val_split = val_split


class NavigationDataset(datasets.GeneratorBasedBuilder):
    BUILDER_CONFIG_CLASS = NavigationConfig
    BUILDER_CONFIGS = [
        NavigationConfig(
            name="processed_navigation",
            version="2.0.0",
            description="Refactored navigation dataset (Track 1 ego frame, k=2 context).",
            tasks=["navigation_simulation"],
            modes=["instruction_navigation", "task_level_evaluation"],
            data_dir="go_stanford",
            val_split="val_seen",
        )
    ]
    DEFAULT_CONFIG_NAME = "processed_navigation"

    def _info(self):
        features = datasets.Features({
            'idx': datasets.Value('int32'),
            "input_text": datasets.Value("string"),
            "input_imgs": datasets.Sequence(datasets.Image()),
            'gt_next_action': datasets.Value("string"),
            "label_text": datasets.Value("string"),
            "label_imgs": datasets.Sequence(datasets.Image()),
            "label_img_paths": datasets.Sequence(datasets.Value("string")),
            "input_img_paths": datasets.Sequence(datasets.Value("string")),
            'task': datasets.Value('string'),
            'train_task': datasets.Value("string"),
            'coords': datasets.Sequence(datasets.Sequence(datasets.Value("float32"))),  # sequence of [x,y,yaw]
            "action_vector": datasets.Sequence(datasets.Value("float32")),
            "instruction": datasets.Value("string"),
        })
        return datasets.DatasetInfo(features=features)

    def _split_generators(self, dl_manager):
        data_root = self.config.data_dir
        train_split_dir = os.path.join(data_root, "train")

        if os.path.isdir(train_split_dir):
            val_split = getattr(self.config, "val_split", "val_seen") or "val_seen"
            val_split_dir = os.path.join(data_root, val_split)
            if not os.path.isdir(val_split_dir):
                raise FileNotFoundError(
                    f"Released LCVN validation split directory not found: {val_split_dir}"
                )

            train_dirs = [
                os.path.join(train_split_dir, d)
                for d in sorted(os.listdir(train_split_dir))
                if os.path.isdir(os.path.join(train_split_dir, d))
            ]
            val_dirs = [
                os.path.join(val_split_dir, d)
                for d in sorted(os.listdir(val_split_dir))
                if os.path.isdir(os.path.join(val_split_dir, d))
            ]
            return [
                datasets.SplitGenerator(
                    name=datasets.Split.TRAIN,
                    gen_kwargs={"traj_dirs": train_dirs, "split": datasets.Split.TRAIN},
                ),
                datasets.SplitGenerator(
                    name=datasets.Split.VALIDATION,
                    gen_kwargs={"traj_dirs": val_dirs, "split": datasets.Split.VALIDATION},
                ),
                datasets.SplitGenerator(
                    name=datasets.Split.TEST,
                    gen_kwargs={"traj_dirs": val_dirs, "split": datasets.Split.TEST},
                ),
            ]

        all_traj_names = sorted(
            [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
        )
        random.seed(42)
        random.shuffle(all_traj_names)

        total_used_ratio = 1  # Use 100% of the data
        train_ratio, dev_ratio, test_ratio = 0.8, 0.1, 0.1
        total_count = int(len(all_traj_names) * total_used_ratio)
        split_point1 = int(total_count * train_ratio)
        split_point2 = split_point1 + int(total_count * dev_ratio)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "traj_dirs": [os.path.join(data_root, name) for name in all_traj_names[:split_point1]],
                    "split": datasets.Split.TRAIN,
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "traj_dirs": [os.path.join(data_root, name) for name in all_traj_names[split_point1:split_point2]],
                    "split": datasets.Split.VALIDATION,
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "traj_dirs": [os.path.join(data_root, name) for name in all_traj_names[split_point2:total_count]],
                    "split": datasets.Split.TEST,
                },
            ),
        ]

    def _load_and_validate_trajectory(self, traj_dir):
        """Loads and validates data for a single trajectory."""
        pkl_path = os.path.join(traj_dir, "traj_data.pkl")
        if not os.path.exists(pkl_path):
            return None

        try:
            with open(pkl_path, "rb") as f:
                pkl_data = _CompatUnpickler(f).load()
            positions = np.array(pkl_data['position'], dtype=float)
            yaws = np.array(pkl_data['yaw'], dtype=float).reshape(-1, 1)

            if not (
                positions.ndim == 2
                and positions.shape[1] == 2
                and yaws.ndim == 2
                and yaws.shape[1] == 1
                and positions.shape[0] == yaws.shape[0]
            ):
                return None

            traj_len = positions.shape[0]
            image_files = sorted(
                [f for f in os.listdir(traj_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))],
                key=lambda f: int(os.path.splitext(f)[0]),
            )
            image_paths = [os.path.join(traj_dir, f) for f in image_files]

            if len(image_paths) != traj_len:
                return None

            states_xy_yaw = np.concatenate([positions, yaws], axis=1).tolist()
            return {
                "pkl_data": pkl_data,
                "image_paths": image_paths,
                "traj_len": traj_len,
                "states_xy_yaw": states_xy_yaw,
                "instruction_str": pkl_data.get("instruction") or "",
            }
        except (IOError, pickle.UnpicklingError, KeyError, ValueError):
            return None

    def _prepare_actions(self, pkl_data, states_xy_yaw):
        delta_actions = pkl_data.get("delta")
        num_transitions = max(0, len(states_xy_yaw) - 1)
        if delta_actions is not None:
            delta_actions = np.array(delta_actions, dtype=np.float64)
            if delta_actions.ndim == 1:
                delta_actions = (
                    delta_actions.reshape(-1, 3)
                    if delta_actions.size > 0
                    else np.zeros((0, 3), dtype=np.float64)
                )
            ego_actions = [
                world_to_ego_delta(delta_actions[k], states_xy_yaw[k][2])
                for k in range(min(num_transitions, delta_actions.shape[0]))
            ]
            for k in range(len(ego_actions), num_transitions):
                ego_actions.append(calculate_action_delta(states_xy_yaw[k], states_xy_yaw[k + 1]))
            return ego_actions

        return [
            calculate_action_delta(states_xy_yaw[k], states_xy_yaw[k + 1])
            for k in range(num_transitions)
        ]

    def _get_dataset_ranges(self, image_path):
        """Determine the dataset ranges based on the image path."""
        return get_dataset_ranges_by_path(image_path)

    def _prepare_instruction_sample(
        self, k, len_seq, all_image_paths, actions, states_xy_yaw, ranges, instruction_str
    ):
        start_path = all_image_paths[0]
        prev_path = all_image_paths[max(0, k - 1)]
        current_path = all_image_paths[k]
        next_path = all_image_paths[k + 1] if k + 1 < len_seq else all_image_paths[k]

        current_action = [0.0, 0.0, 0.0] if k == 0 else actions[k - 1]
        current_action_str = action_to_text(current_action)

        next_action = actions[k] if k < len_seq - 1 else [0.0, 0.0, 0.0]
        next_action_text = action_to_text(next_action) if k < len_seq - 1 else "Stop"

        input_text = build_instruction_prompt(
            instruction_str=instruction_str,
            current_action_str=current_action_str,
            dxy_range=tuple(ranges["dxy"]),
            dyaw_range=tuple(ranges["dyaw"]),
        )

        return {
            "input_text": input_text,
            "input_imgs": [start_path, prev_path, current_path],
            "input_img_paths": [start_path, prev_path, current_path],
            "gt_next_action": next_action_text,
            "label_text": f"{next_action_text} <image>",
            "label_imgs": [next_path],
            "label_img_paths": [next_path],
            "train_task": "instruction_navigation",
            "coords": states_xy_yaw[: k + 1],
            "action_vector": next_action,
            "instruction": instruction_str or "",
        }

    def _prepare_task_level_sample(
        self, len_seq, all_image_paths, actions, states_xy_yaw, instruction_str
    ):
        input_text = (
            "Task: Full Navigation Task\n"
            "Description: Navigate from the start observation to the goal observation. "
            "Start Observation: <image>\nGoal Observation: <image>\n"
        )
        return {
            "input_text": input_text,
            "input_imgs": [all_image_paths[0], all_image_paths[len_seq - 1]],
            "input_img_paths": [all_image_paths[0], all_image_paths[len_seq - 1]],
            "gt_next_action": "",
            "label_text": "",
            "label_imgs": [all_image_paths[len_seq - 1]],
            "label_img_paths": [all_image_paths[len_seq - 1]],
            "train_task": "task_level_evaluation",
            "coords": states_xy_yaw,
            "action_vector": [],
            "instruction": instruction_str or "",
        }

    def _generate_examples(self, traj_dirs, split):
        global_idx = 0
        for traj_dir in traj_dirs:
            traj_data = self._load_and_validate_trajectory(traj_dir)
            if not traj_data:
                continue
            trajectory_ranges = self._get_dataset_ranges(traj_data["image_paths"][0])
            actions = self._prepare_actions(traj_data["pkl_data"], traj_data["states_xy_yaw"])
            num_frames = len(traj_data["image_paths"])
            if num_frames == 0:
                continue

            if "task_level_evaluation" in self.config.modes and split == datasets.Split.TEST:
                sample = self._prepare_task_level_sample(
                    num_frames,
                    traj_data["image_paths"],
                    actions,
                    traj_data["states_xy_yaw"],
                    traj_data["instruction_str"],
                )
                sample.update({'task': self.config.tasks[0], 'idx': global_idx})
                yield global_idx, sample
                global_idx += 1

            if "instruction_navigation" in self.config.modes and split != datasets.Split.TEST:
                for k in range(num_frames):
                    sample = self._prepare_instruction_sample(
                        k,
                        num_frames,
                        traj_data["image_paths"],
                        actions,
                        traj_data["states_xy_yaw"],
                        trajectory_ranges,
                        traj_data["instruction_str"],
                    )
                    sample.update({'task': self.config.tasks[0], 'idx': global_idx})
                    yield global_idx, sample
                    global_idx += 1
