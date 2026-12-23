<h1 align="center">
  <strong>[NeurIPS 2026 Oral] 🔮 Language-Conditioned World Modeling for Visual Navigation</strong>
</h1>

<p align="center">
  Yifei Dong<sup>1,*</sup>,
  Fengyi Wu<sup>1,*</sup>,
  Yilong Dai<sup>1</sup>,
  Lingdong Kong<sup>2</sup>,
  Guangyu Chen<sup>1</sup>,
  Yetong Sha<sup>1</sup>,
  Qiyu Hu<sup>1</sup>, <br>
  Feng Liu<sup>3</sup>,
  Siyu Huang<sup>4</sup>,
  Qi Dai<sup>5</sup>,
  Zhi-Qi Cheng<sup>1,†</sup>
  <br><br>
  <sup>1</sup>University of Washington,
  <sup>2</sup>National University of Singapore,
  <sup>3</sup>Drexel University, <br>
  <sup>4</sup>Clemson University,
  <sup>5</sup>Microsoft Research
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.26741" target="_blank">
    <img src="https://img.shields.io/badge/ArXiv-2603.26741-red">
  </a>
  <a href="https://uwmilab.github.io/LCVN-webpage/" target="_blank">
    <img src="https://img.shields.io/badge/Project-LCVN-blue">
  </a>
  <a href="https://huggingface.co/datasets/fly1113/LCVN" target="_blank">
    <img src="https://img.shields.io/badge/Dataset-LCVN_Dataset-yellow?logo=huggingface&logoColor=white">
  </a>
  <a href="https://huggingface.co/fly1113/LCVN_Model/tree/main" target="_blank">
    <img src="https://img.shields.io/badge/Model-LCVN_Model-blue?logo=huggingface&logoColor=white">
  </a>
  <a href="https://www.codabench.org/competitions/18185/" target="_blank">
    <img src="https://img.shields.io/badge/Leaderboard-Codabench-orange">
  </a>
  <a href="https://github.com/F1y1113/LCVN" target="_blank">
    <img src="https://img.shields.io/badge/License-MIT-green">
  </a>
</p>
<p align="center">
  <img src="assets/lcvn.jpg" alt="task" width="660"/>
</p>

## 📰 News

- **[2026-09]** 🏆 We are organizing the [**WorldNav track**](https://f1y1113.github.io/worldnav-challenge/) of the [RoboWorld Challenge 2026](https://roboworld2026.github.io/), affiliated with the [RoboPAD Workshop](https://robotpad2026.github.io/) at NeurIPS 2026. Join us in advancing world modeling for navigation, participants from all backgrounds are welcome!
- **[2026-09]** 🎉 [LCVN](https://arxiv.org/abs/2603.26741) has been accepted to **NeurIPS 2026** as an **Oral** presentation!
- **[2026-03]** 🚀 We introduce [LCVN](https://github.com/UWMILab/LCVN), connecting language grounding, future-state prediction, and action generation for visual navigation, with a benchmark of **39,016 trajectories** and **117,048 human-verified instructions**. Check out our [Technical Report](https://arxiv.org/abs/2603.26741)!

**LCVN** studies language-conditioned visual navigation, where an embodied agent follows natural language instructions based solely on an initial egocentric observation without access to goal images or intermediate environmental feedback. We formulate this as open-loop trajectory prediction conditioned on linguistic instructions and introduce the **LCVN Dataset**, a benchmark of 39,016 trajectories and 117,048 human-verified instructions spanning diverse environments and instruction styles. We propose two complementary model families: **LCVN-WM + LCVN-AC**, combining a diffusion-based world model with a latent-space actor–critic agent trained via intrinsic rewards, and **LCVN-Uni**, an autoregressive multimodal architecture that jointly predicts actions and future observations in a single forward pass.

---

## 📑 Table of Contents

- [LCVN](#lcvn)
  - [Table of Contents](#-table-of-contents)
  - [Getting Started](#-getting-started)
  - [LCVN Dataset](#-lcvn-dataset)
  - [LCVN-WM](#-lcvn-wm)
  - [LCVN-AC](#-lcvn-ac)
  - [LCVN-Uni](#-lcvn-uni)
  - [Citation](#-citation)

---

## 🚀 Getting Started

Clone the repository and enter the project directory:

```bash
git clone https://github.com/UWMILab/LCVN.git
cd LCVN
```

---

## 🗂️ LCVN Dataset


### Data Preparation

We host the LCVN dataset on Hugging Face: [fly1113/LCVN](https://huggingface.co/datasets/fly1113/LCVN).

<details>
<summary>Details: Dataset overview, instruction styles, and splits</summary>
<p>LCVN is a language-conditioned visual navigation dataset for open-loop trajectory generation. Given an initial egocentric observation and a natural language instruction, the agent is required to generate the future navigation trajectory without intermediate environmental feedback.</p>
<p>The full LCVN benchmark contains 39,016 trajectories and 117,048 human-verified instructions. Each trajectory is annotated with three instruction styles:</p>
<ul>
<li><strong>Concise</strong>: short instructions containing essential directional cues.</li>
<li><strong>Intricate</strong>: detailed instructions describing visual context, objects, people, and scene layout.</li>
<li><strong>Landmark-grounded</strong>: instructions explicitly anchored to salient environmental landmarks.</li>
</ul>
<p>The current Hugging Face release contains three splits:</p>
<ul>
<li><code>train.tar</code>: training split.</li>
<li><code>val_seen.tar</code>: validation split from seen environments.</li>
<li><code>val_unseen.tar</code>: validation split from unseen environments.</li>
</ul>
<p>Go Stanford, ReCon, SCAND, and HuRoN are used for training and in-domain evaluation, while TartanDrive is reserved for unseen-environment evaluation.</p>
</details>

To download and extract all released splits into `data/lcvn/` with a single command:

```bash
bash download_data.sh
```

After extraction, the expected directory structure is:

```text
data/
└── lcvn/
    ├── train/
    │   ├── {trajectory_id}/
    │   │   ├── 0.jpg
    │   │   ├── 1.jpg
    │   │   ├── ...
    │   │   ├── n.jpg
    │   │   └── traj_data.pkl
    │   └── ...
    ├── val_seen/
    │   └── ...
    └── val_unseen/
        └── ...
```

Each `{trajectory_id}/` folder contains a sequence of egocentric RGB frames (`0.jpg`, `1.jpg`, ..., `n.jpg`) and a `traj_data.pkl` file storing trajectory metadata such as navigation actions, pose-related information, and language instructions.

---

## 🧠 LCVN-WM

LCVN-WM is a diffusion-based world model that imagines future visual states conditioned on actions and language instructions. It is built on the LDiT (Language-conditioned Diffusion Transformer) backbone.

<p align="center">
  <img src="assets/lcvn-wm-ac.jpg" alt="wm" width="800"/>
</p>

### Installation

```bash
conda env create -f environment.yml
conda activate lcvn
pip install -r requirements.txt
pip install -e ./lcvn-ac --no-deps
```

Verify the installation:

```bash
python -c 'import lcvn_ac; import torch; print("Installation successful!")'
```

Create the outputs directory:

```bash
mkdir -p outputs
```

### Weights & Biases (wandb)

`lcvn-wm/configurations/config.yaml` defaults to `wandb.mode=offline` for zero-login local/cluster runs. To enable cloud logging with [wandb](https://wandb.ai), log in and pass `WANDB_MODE=online` together with `wandb.entity=<YOUR_WANDB_ENTITY>`:

```bash
wandb login
```

You can keep `WANDB_MODE=offline` (or omit it) to run without cloud logging.

### Data Processing

Run the full pipeline script to preprocess each released split into training-ready format:

```bash
cd lcvn-wm
bash build_lcvn_pipeline.sh
```

Or download the preprocessed files from Hugging Face to skip Steps 1–6: download [`vae.ckpt`](https://huggingface.co/fly1113/LCVN_Model/blob/main/vae.ckpt) and place it at `outputs/vae.ckpt`, and download [`processed_lcvn.tar`](https://huggingface.co/datasets/fly1113/LCVN/blob/main/processed_lcvn.tar) and extract it to `lcvn-wm/data/lcvn/`.

Expected processed layout under `LCVN/`:

```text
outputs/vae.ckpt                                                      # trained custom ImageVAE
lcvn-wm/data/lcvn/
├── metadata/{training,validation_seen,validation_unseen}.pt          # trajectory metadata & conditions (LCVN-WM)
├── latents/{training,validation_seen,validation_unseen}/*_latent.pt  # VAE-encoded bfloat16 latents (LCVN-WM)
└── {training,validation_seen,validation_unseen}/                     # cached features (LCVN-AC)
```

<details>
<summary>Details: What <code>build_lcvn_pipeline.sh</code> does (Steps 1–6)</summary>
<p>This script prepares the dataset end-to-end in the following order:</p>
<ol>
<li><strong>Build metadata</strong> separately for <code>train</code>, <code>val_seen</code>, and <code>val_unseen</code></li>
<li><strong>Encode frames → latents</strong> using <code>stabilityai/sd-vae-ft-ema</code> (initial encoding)</li>
<li><strong>Build initial cache</strong> from the SD-VAE latents</li>
<li><strong>Train custom VAE</strong> on this dataset</li>
<li><strong>Re-encode frames</strong> with the trained VAE</li>
<li><strong>Rebuild final cache</strong> using the new latents</li>
</ol>
<p>Each step can be skipped individually by setting the corresponding <code>RUN_STEPx=0</code> environment variable.</p>
</details>


### Pretrained Checkpoints

We prepare [`social_dit_xl_lang.ckpt`](https://huggingface.co/fly1113/LCVN_Model/blob/main/social_dit_xl_lang.ckpt) at [Hugging Face](https://huggingface.co/fly1113/LCVN_Model/tree/main), you can download and place it at `outputs/social_dit_xl_lang.ckpt` (alongside [`vae.ckpt`](https://huggingface.co/fly1113/LCVN_Model/blob/main/vae.ckpt) at `outputs/vae.ckpt`).

Or you can train from scratch on 4× A100 80GB GPUs for ~42 hours with the following command:

### Train

```bash
python -m main '+name=LcvnWM_Social_DiT_XL' dataset=lcvn algorithm=ldit_video_social experiment=video_generation dataset.split_name_map.validation=validation_seen +logger.wandb.log_model=False
```

**Optional: enable online wandb logging** — prepend `WANDB_MODE=online` and append:

```bash
wandb.entity=<YOUR_WANDB_ENTITY>
```

**Optional: resume from a checkpoint** — append this argument to the end of the command above (separated by a space):

```
load='"/path/to/checkpoint.ckpt"'
```

> **Note:** The nested quotes are required by Hydra to parse paths containing `=`.

The latest checkpoint is automatically copied to `outputs/social_dit_xl_lang.ckpt` at the end of training. During training, `training` is always read from `lcvn-wm/data/lcvn/training/`, while the validation loader can be switched between `validation_seen` and `validation_unseen` through `dataset.split_name_map.validation=...`.

### Evaluation

The current public LCVN release does not provide a separate `test` split. Use the validation task and explicitly choose which processed validation split to evaluate on.

**Validation on seen environments**

```bash
python -m main '+name=LcvnWM_ValSeen' dataset=lcvn algorithm=ldit_video_social experiment=video_generation experiment.tasks=[validation] dataset.split_name_map.validation=validation_seen experiment.ema.enable=True load="../outputs/social_dit_xl_lang.ckpt" +logger.wandb.log_model=False
```

**Validation on unseen environments**

```bash
python -m main '+name=LcvnWM_ValUnseen' dataset=lcvn algorithm=ldit_video_social experiment=video_generation experiment.tasks=[validation] dataset.split_name_map.validation=validation_unseen experiment.ema.enable=True load="../outputs/social_dit_xl_lang.ckpt" +logger.wandb.log_model=False
```

**Optional: enable online wandb logging** — prepend `WANDB_MODE=online` and append:

```bash
wandb.entity=<YOUR_WANDB_ENTITY>
```

---

## 🤖 LCVN-AC

LCVN-AC is a latent-space actor–critic agent that learns navigation policies from intrinsic rollout rewards generated by LCVN-WM.

Navigate to the `lcvn-ac` directory:

```bash
cd ../lcvn-ac
```

Before training, verify `config/train_dfot.yaml` has the correct checkpoint paths:
- `dfot_checkpoint_path: ../outputs/social_dit_xl_lang.ckpt`
- `dfot_vae_checkpoint_path: ../outputs/vae.ckpt`

### Pretrained Checkpoints

We prepare [`lcvn_ac_lang.ckpt`](https://huggingface.co/fly1113/LCVN_Model/blob/main/lcvn_ac_lang.ckpt) at [Hugging Face](https://huggingface.co/fly1113/LCVN_Model/tree/main), you can download and place it at `../outputs/lcvn_ac_lang.ckpt`. We optimized the training speed of LCVN-AC, so some metrics may differ slightly from the paper.

Or you can train from scratch on 4× A100 80GB GPUs for ~49 hours with the following command:

### Train

**Default (4 GPUs):**

```bash
LCVN_VAL_SPLIT_NAME=validation_seen ./train_ac.sh datamodule.batch_size=32
```

**Single GPU:**

```bash
LCVN_VAL_SPLIT_NAME=validation_seen NPROC=1 ./train_ac.sh datamodule.batch_size=32
```

**Resume from checkpoint (4 GPUs):**

```bash
LCVN_VAL_SPLIT_NAME=validation_seen ./train_ac.sh datamodule.batch_size=32 ckpt_path=/path/to/model_weights/last.ckpt
```

**Resume from checkpoint (single GPU):**

```bash
LCVN_VAL_SPLIT_NAME=validation_seen NPROC=1 ./train_ac.sh datamodule.batch_size=32 ckpt_path=/path/to/model_weights/last.ckpt
```

AC training reads training data from `datamodule.root_data_dir` (default `../lcvn-wm/data/lcvn`). The validation side is switched by `LCVN_VAL_SPLIT_NAME`, so you can point it to either `validation_seen` or `validation_unseen` without touching the trainer logic. `ckpt_path=...` only controls which checkpoint to resume from; it is independent of the validation split choice.

`train_ac.sh` defaults to 4 GPUs. Set `NPROC=1` to run the same entrypoint on a single GPU; the wrapper will also switch `trainer.devices` to `1` automatically unless you explicitly override it. Training checkpoints are written by Hydra under `lcvn-ac/logs/dfot_training/.../model_weights/`, and the latest checkpoint is typically `model_weights/last.ckpt`.

### Evaluation

The public release does not include a separate AC test split either, so evaluation should read from the processed validation split directly (`--stop-mode autonomous` by default):

**Validation on seen environments**

```bash
python scripts/eval_ac_4gpu.py --ckpt ../outputs/lcvn_ac_lang.ckpt --split validation_seen --output-json eval_val_seen.json
```

**Validation on unseen environments**

```bash
python scripts/eval_ac_4gpu.py --ckpt ../outputs/lcvn_ac_lang.ckpt --split validation_unseen --output-json eval_val_unseen.json
```

---

## 🔄 LCVN-Uni

**LCVN-Uni** is an alternative agent that adopts an autoregressive multimodal backbone to jointly predict both actions and future observations in a single forward pass. It uses a separate environment from LCVN-WM + LCVN-AC.

### Environment Setup

```bash
cd lcvn-uni
conda create -n lcvn-uni python=3.10
conda activate lcvn-uni
pip install torch==2.4.0
pip install -r requirements.txt --user
```

### Training

```bash
bash train.sh
```

> Before running, make sure the dataset path, output path, and GPU settings in `train.sh` are correct.

### Evaluation

```bash
bash eval.sh
```

> Before running, make sure the checkpoint path, dataset path, and GPU settings in `eval.sh` are correct.

---

## 📄 Citation

If you find this work useful, please consider citing UniWM and LCVN:

```bibtex
@inproceedings{dong2026uniwm,
  title={Towards Unified World Models for Visual Navigation via Memory-Augmented Planning and Foresight},
  author={Dong, Yifei and Wu, Fengyi and Chen, Guangyu and Kong, Lingdong and Hu, Qiyu and Zhou, Yuxuan and Zhu, Xu and Sun, Jingdong and He, Jun-Yan and Dai, Qi and Hauptmann, Alexander G. and Cheng, Zhi-Qi},
  booktitle={European Conference on Computer Vision},
  pages={276--295},
  year={2026},
  organization={Springer},
  url={https://arxiv.org/abs/2510.08713}
}

@inproceedings{dong2026lcvn,
  title={{Language-Conditioned World Modeling for Visual Navigation}},
  author={Dong, Yifei and Wu, Fengyi and Dai, Yilong and Kong, Lingdong and Chen, Guangyu and Sha, Yetong and Hu, Qiyu and Liu, Feng and Huang, Siyu and Dai, Qi and Cheng, Zhi-Qi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://arxiv.org/abs/2603.26741}
}
```

## 🤝 Acknowledgments

This work is built based on [UniWM](https://github.com/F1y1113/UniWM), [DFoT](https://github.com/kwsong0113/diffusion-forcing-transformer) and [LUMOS](https://github.com/nematoli/lumos). Thanks to all the authors for their great work. We also thank Bohan Xiong for his contributions to the code implementation and maintenance.
