import math
import os
import pickle
import py_compile
import sys
import types
import unittest
import yaml
import numpy as np
import torch

UNI_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if UNI_ROOT not in sys.path:
    sys.path.insert(0, UNI_ROOT)

_local_data = os.path.abspath(os.path.join(UNI_ROOT, "..", "data", "lcvn"))
DATA_ROOT = os.environ.get("LCVN_DATA_ROOT", _local_data if os.path.isdir(_local_data) else "/data/yifei/LCVN/data/lcvn")


def _ensure_datasets_stub():
    try:
        import datasets
        _ = datasets.Features
        return datasets
    except Exception:
        pass

    ds = types.ModuleType("datasets")

    class BuilderConfig:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class GeneratorBasedBuilder:
        def __init__(self, config=None):
            self.config = config

    class SplitGenerator:
        def __init__(self, name, gen_kwargs):
            self.name = name
            self.gen_kwargs = gen_kwargs

    class DatasetInfo:
        def __init__(self, features=None):
            self.features = features

    class Features(dict):
        pass

    ds.BuilderConfig = BuilderConfig
    ds.GeneratorBasedBuilder = GeneratorBasedBuilder
    ds.SplitGenerator = SplitGenerator
    ds.DatasetInfo = DatasetInfo
    ds.Features = Features
    ds.Sequence = lambda x: ("Sequence", x)
    ds.Image = lambda: "Image"
    ds.Value = lambda t: ("Value", t)
    ds.Split = types.SimpleNamespace(TRAIN="train", VALIDATION="validation", TEST="test")
    sys.modules["datasets"] = ds
    return ds


def _ensure_optional_eval_stubs():
    """Stub optional lcvn-uni-only packages when running CPU unit tests in the shared lcvn env."""
    for mod_name in (
        "evo", "evo.core", "evo.core.trajectory", "evo.core.sync", "evo.core.metrics",
        "evo.main_ape", "evo.main_rpe", "dreamsim", "pytorch_msssim",
        "lpips", "torchmetrics", "torchmetrics.image", "torchmetrics.image.fid",
    ):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except Exception:
                m = types.ModuleType(mod_name)
                if mod_name == "evo.core.trajectory":
                    m.PoseTrajectory3D = object
                elif mod_name == "evo.core.metrics":
                    m.PoseRelation = types.SimpleNamespace(translation_part="t", rotation_part="r")
                    m.Unit = types.SimpleNamespace(frames="f")
                elif mod_name == "dreamsim":
                    m.dreamsim = lambda **kw: (None, None)
                elif mod_name == "pytorch_msssim":
                    m.ssim = lambda *a, **kw: torch.tensor(0.0)
                elif mod_name == "lpips":
                    m.LPIPS = lambda **kw: None
                elif mod_name == "torchmetrics.image.fid":
                    m.FrechetInceptionDistance = object
                sys.modules[mod_name] = m

    try:
        from transformers import Trainer, Seq2SeqTrainer
    except Exception:
        tf = sys.modules.get("transformers") or types.ModuleType("transformers")
        tf.Trainer = type("Trainer", (), {})
        tf.Seq2SeqTrainer = type("Seq2SeqTrainer", (), {})
        tf.Seq2SeqTrainingArguments = type("Seq2SeqTrainingArguments", (), {})
        tf.AutoProcessor = type("AutoProcessor", (), {})
        tf.StoppingCriteriaList = list
        tf.StopStringCriteria = type("StopStringCriteria", (), {})

        tf_utils = types.ModuleType("transformers.utils")
        tf_utils.is_peft_available = lambda: False
        tf_utils.logging = types.SimpleNamespace(get_logger=lambda name=None: None)
        tf_auto = types.ModuleType("transformers.models.auto.modeling_auto")
        tf_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = {}
        tf_ds = types.ModuleType("transformers.deepspeed")
        tf_ds.is_deepspeed_zero3_enabled = lambda: False
        tf_fu = types.ModuleType("transformers.file_utils")
        tf_fu.is_datasets_available = lambda: False
        tf_tu = types.ModuleType("transformers.trainer_utils")
        tf_tu.EvalPrediction = object
        tf_tu.PredictionOutput = object
        tf_tu.EvalLoopOutput = object
        tf_tu.speed_metrics = lambda *a, **kw: {}
        tf_tu.has_length = lambda x: hasattr(x, "__len__")
        tf_pu = types.ModuleType("transformers.trainer_pt_utils")
        tf_pu.EvalLoopContainer = object
        tf_pu.IterableDatasetShard = object
        tf_pu.find_batch_size = lambda x: 1
        tf_ids = types.ModuleType("transformers.integrations.deepspeed")
        tf_ids.deepspeed_init = lambda *a, **kw: (None, None)
        tf_gc = types.ModuleType("transformers.generation.configuration_utils")
        tf_gc.GenerationConfig = object
        tf_gl = types.ModuleType("transformers.generation.logits_process")
        tf_gl.LogitsProcessorList = list

        # Dummy Chameleon base modules for import compatibility
        tf_mod = types.ModuleType("transformers.models")
        tf_cham = types.ModuleType("transformers.models.chameleon")
        tf_cham_cfg = types.ModuleType("transformers.models.chameleon.configuration_chameleon")
        tf_cham_cfg.ChameleonConfig = object
        tf_cham_cfg.ChameleonVQVAEConfig = object

        for k, v in {
            "transformers": tf,
            "transformers.utils": tf_utils,
            "transformers.models": tf_mod,
            "transformers.models.auto": types.ModuleType("transformers.models.auto"),
            "transformers.models.auto.modeling_auto": tf_auto,
            "transformers.models.chameleon": tf_cham,
            "transformers.models.chameleon.configuration_chameleon": tf_cham_cfg,
            "transformers.deepspeed": tf_ds,
            "transformers.file_utils": tf_fu,
            "transformers.trainer_utils": tf_tu,
            "transformers.trainer_pt_utils": tf_pu,
            "transformers.integrations": types.ModuleType("transformers.integrations"),
            "transformers.integrations.deepspeed": tf_ids,
            "transformers.generation": types.ModuleType("transformers.generation"),
            "transformers.generation.configuration_utils": tf_gc,
            "transformers.generation.logits_process": tf_gl,
        }.items():
            sys.modules[k] = v

        # Stub lcvnuni.memory_bank if custom_chameleon requires transformers internals
        mb = types.ModuleType("lcvnuni.memory_bank")
        mb.MemoryBankAnoleForConditionalGeneration = object
        sys.modules["lcvnuni.memory_bank"] = mb


class TestLcvnUniFixes(unittest.TestCase):
    def test_01_py_compile_all_python_files(self):
        py_files = []
        for root, _, files in os.walk(UNI_ROOT):
            for fn in files:
                if fn.endswith(".py"):
                    py_files.append(os.path.join(root, fn))
        self.assertGreater(len(py_files), 15)
        for p in py_files:
            py_compile.compile(p, doraise=True)

    def test_02_action_utils_wrap_and_zero_oov_real_data(self):
        from scripts.action_utils import (
            action_to_text,
            extract_bin_values,
            generate_bin_tokens,
            wrap_angle_rad,
        )

        with open(os.path.join(UNI_ROOT, "cfg/interleaved.yaml")) as f:
            cfg = yaml.safe_load(f)["action_token_generation"]

        vocab = set(
            generate_bin_tokens("dx", cfg["min_dxy"], cfg["max_dxy"], cfg["bin_step"])
            + generate_bin_tokens("dy", cfg["min_dxy"], cfg["max_dxy"], cfg["bin_step"])
            + generate_bin_tokens("dyaw", cfg["min_dyaw"], cfg["max_dyaw"], cfg["bin_step"])
        )

        for raw_dyaw in [-6.2782, 6.2656, -3.089, 3.1415]:
            txt = action_to_text([0.12, -0.34, raw_dyaw])
            for tok in [w.strip(",") for w in txt.split() if w.startswith("<")]:
                self.assertIn(tok, vocab, f"OOV token {tok} for dyaw={raw_dyaw}")
            dec_dyaw = extract_bin_values(txt, "dyaw", cfg["bin_step"])
            self.assertLessEqual(abs(dec_dyaw - wrap_angle_rad(raw_dyaw)), 0.011)

        if os.path.isdir(DATA_ROOT):
            for split in ("train", "val_seen", "val_unseen"):
                sp = os.path.join(DATA_ROOT, split)
                dirs = sorted(os.listdir(sp))[:: max(1, len(os.listdir(sp)) // 60)]
                for d in dirs:
                    pkl_p = os.path.join(sp, d, "traj_data.pkl")
                    if not os.path.isfile(pkl_p):
                        continue
                    with open(pkl_p, "rb") as f:
                        delta = np.array(pickle.load(f)["delta"], dtype=np.float64)
                    for row in delta:
                        txt = action_to_text(row)
                        for tok in [w.strip(",") for w in txt.split() if w.startswith("<")]:
                            self.assertIn(tok, vocab, f"OOV {tok} in {split}/{d}: {row}")

    def test_03_navigation_released_splits_and_schema(self):
        datasets = _ensure_datasets_stub()
        from scripts.navigation import NavigationConfig, NavigationDataset

        if not os.path.isdir(DATA_ROOT):
            self.skipTest("DATA_ROOT not available")

        for val_split in ("val_seen", "val_unseen"):
            try:
                builder = NavigationDataset(
                    tasks=["navigation_simulation"],
                    modes=["instruction_navigation", "task_level_evaluation"],
                    data_dir=DATA_ROOT,
                    val_split=val_split,
                )
            except TypeError:
                cfg = NavigationConfig(
                    name="processed_navigation",
                    tasks=["navigation_simulation"],
                    modes=["instruction_navigation", "task_level_evaluation"],
                    data_dir=DATA_ROOT,
                    val_split=val_split,
                )
                builder = NavigationDataset(config=cfg)
            info = builder._info()
            feature_keys = set(info.features.keys())

            splits = builder._split_generators(None)
            self.assertEqual(len(splits), 3)
            train_gen, val_gen, test_gen = splits
            self.assertEqual(len(train_gen.gen_kwargs["traj_dirs"]), 86439)
            expected_val_count = 10806 if val_split == "val_seen" else 4500
            self.assertEqual(len(val_gen.gen_kwargs["traj_dirs"]), expected_val_count)
            self.assertEqual(len(test_gen.gen_kwargs["traj_dirs"]), expected_val_count)

            val_samples = list(builder._generate_examples(val_gen.gen_kwargs["traj_dirs"][:3], datasets.Split.VALIDATION))
            test_samples = list(builder._generate_examples(test_gen.gen_kwargs["traj_dirs"][:3], datasets.Split.TEST))
            self.assertGreater(len(val_samples), 10)
            self.assertEqual(len(test_samples), 3)

            for _, s in val_samples + test_samples:
                self.assertEqual(set(s.keys()), feature_keys)
                self.assertTrue(all(isinstance(p, str) and os.path.isfile(p) for p in s["input_imgs"]))
                self.assertTrue(all(isinstance(p, str) and os.path.isfile(p) for p in s["label_imgs"]))
                if s["action_vector"]:
                    self.assertLessEqual(abs(s["action_vector"][2]), math.pi + 1e-6)

    def test_04_postprocess_logits_and_collator(self):
        _ensure_optional_eval_stubs()
        from scripts.postprocess_logits_utils import split_token_sequence
        from scripts.data_collator import customize_data_collator

        boi, eoi, pad = 8197, 8196, 0
        toks = torch.tensor([[boi] + [100] * 10 + [eoi]], dtype=torch.long)
        res = split_token_sequence(toks, image_seq_length=784, boi=boi, eoi=eoi, max_length=16, pad_token_id=pad)
        self.assertEqual(res["texts"].shape, (1, 16))
        self.assertIsNone(res["images"])

        toks_ok = torch.tensor([[11, 12, boi] + [200] * 784 + [eoi]], dtype=torch.long)
        res_ok = split_token_sequence(toks_ok, image_seq_length=784, boi=boi, eoi=eoi, max_length=8, pad_token_id=pad)
        self.assertEqual(res_ok["texts"].shape, (1, 8))
        self.assertIsNotNone(res_ok["images"])
        self.assertEqual(res_ok["images"][0].shape, (1, 784))

        f1 = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]]), "labels": torch.tensor([[-100, 5, 6]])}
        f2 = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.tensor([[1, 1, 1, 1]]), "labels": torch.tensor([[-100, -100, 7, 8]])}
        batch = customize_data_collator([f1, f2])
        self.assertEqual(batch["labels"].shape, (2, 4))
        self.assertEqual(batch["labels"][0, 3].item(), -100)

    def test_05_trainer_boi_split_sharding_and_static_checks(self):
        _ensure_optional_eval_stubs()
        from scripts.customize_trainer import CustomizeSeq2SeqTrainer

        boi_id = 8197
        seq = [42, 43, 44, boi_id, 999, 1000]
        extracted = CustomizeSeq2SeqTrainer._extract_action_token_ids_before_boi(seq, boi_id)
        self.assertEqual(extracted, [42, 43, 44])

        total = 103
        seen = []
        for r in range(4):
            seen.extend(CustomizeSeq2SeqTrainer._shard_indices(total, r, 4))
        self.assertEqual(sorted(seen), list(range(total)))

        with open(os.path.join(UNI_ROOT, "train.py")) as f:
            train_src = f.read()
        self.assertIn("bf16=args.bfloat16", train_src)
        self.assertIn("bf16_full_eval=args.bfloat16", train_src)
        self.assertNotIn("setattr(training_args, \"bfloat16\"", train_src)

        with open(os.path.join(UNI_ROOT, "scripts/load_model.py")) as f:
            lm_src = f.read()
        self.assertIn('modules_to_save=["embed_tokens", "lm_head"]', lm_src)
        self.assertNotIn('device_map="cuda"', lm_src)

    def test_06_load_model_clears_checkpoint_truncation_state(self):
        with open(os.path.join(UNI_ROOT, "scripts/load_model.py")) as f:
            lm_src = f.read()
        self.assertIn('init_kwargs.pop("max_length", None)', lm_src)
        self.assertIn("no_padding()", lm_src)
        self.assertIn("no_truncation()", lm_src)

        with open(os.path.join(UNI_ROOT, "scripts/customize_trainer.py")) as f:
            ct_src = f.read()
        self.assertIn("truncation=False", ct_src)

    def test_07_task_level_eval_lossless_resume_scan(self):
        import json
        import tempfile
        _ensure_optional_eval_stubs()
        from scripts.customize_trainer import CustomizeSeq2SeqTrainer

        with tempfile.TemporaryDirectory() as tmpdir:
            # 2 valid cached trajectories (one with missing step_2 PNG -> GENERATION_FAILED)
            for tid, acts, make_pngs in [
                ("traj_ok_0", ["dx: 0.1, dy: 0.0, dyaw: 0.0", "Stop"], [1, 2]),
                ("traj_ok_1", ["dx: 0.2, dy: -0.1, dyaw: 0.05", "dx: 0.1, dy: 0.0, dyaw: 0.0"], [1]),
            ]:
                tdir = os.path.join(tmpdir, tid)
                os.makedirs(tdir, exist_ok=True)
                with open(os.path.join(tdir, "eval_result.json"), "w") as f:
                    json.dump({"trajectory_id": tid, "trajectory_actions": acts, "distance_to_goal": 1.0}, f)
                for s in make_pngs:
                    with open(os.path.join(tdir, f"step_{s}_observation.png"), "wb") as f:
                        f.write(b"png")

            # 1 incomplete dir (no eval_result.json) + 1 corrupt JSON
            os.makedirs(os.path.join(tmpdir, "traj_incomplete_2"), exist_ok=True)
            t3 = os.path.join(tmpdir, "traj_corrupt_3")
            os.makedirs(t3, exist_ok=True)
            with open(os.path.join(t3, "eval_result.json"), "w") as f:
                f.write("{corrupt")

            test_examples = [
                {"input_img_paths": [f"/data/{tid}/0.jpg", f"/data/{tid}/1.jpg"], "label_img_paths": [f"/data/{tid}/1.jpg"]}
                for tid in ["traj_ok_0", "traj_incomplete_2", "traj_ok_1", "traj_corrupt_3"]
            ]
            names, cached, pending = CustomizeSeq2SeqTrainer._scan_cached_trajectories(test_examples, tmpdir)
            self.assertEqual(names, ["traj_ok_0", "traj_incomplete_2", "traj_ok_1", "traj_corrupt_3"])
            self.assertEqual(set(cached.keys()), {"traj_ok_0", "traj_ok_1"})
            self.assertEqual(pending, [1, 3])
            self.assertEqual(cached["traj_ok_1"]["steps"][0]["predicted_observation_path"].endswith("step_1_observation.png"), True)
            self.assertEqual(cached["traj_ok_1"]["steps"][1]["predicted_observation_path"], "GENERATION_FAILED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
