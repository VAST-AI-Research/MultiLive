<h2 align="center">MultiLive: On-Policy Distillation of Video and Multi-View Priors for Multi-View Video Generation</h2>

<p align="center">
  Yifan Niu<sup>1,2,*</sup> · Yang-Tian Sun<sup>1,3,*,†</sup> · Haoran Feng<sup>1,4</sup> ·
  Lu Sheng<sup>2</sup> · Yan-Pei Cao<sup>1,✉</sup> · Zehuan Huang<sup>1,✉,†</sup>
</p>

<p align="center">
  <sup>1</sup>VAST &nbsp; <sup>2</sup>BUAA &nbsp; <sup>3</sup>HKU &nbsp; <sup>4</sup>THU<br>
  <sub>* Equal contribution · ✉ Corresponding authors · † Project leads</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.33958">arXiv</a> ·
  <a href="https://vast-eden.ai/?p=multilive">Project Page</a> ·
  <a href="https://huggingface.co/ToRealU/MultiLive">HuggingFace Checkpoints</a>
</p>

![MultiLive teaser](assets/teaser.jpg)

MultiLive generates synchronized multi-view videos from text and camera conditions by distilling video and multi-view priors into a single generator.

## Highlights

- **No multi-view video training data required.** Uses separately learned video and multi-view priors.
- **Dual-teacher on-policy distillation.** Both teachers supervise the same student-generated sample for temporal and cross-view consistency.
- **4-step generation.** Jointly generates synchronized multi-view videos in 4 denoising steps.

![MultiLive pipeline](assets/pipeline.jpg)

This repository provides **single-GPU inference** and **multi-GPU FSDP training** for both:
- **T2MV (Wan 2.1 1.3B)**: Text-to-multi-view video generation (**4-view, 81 frames** in **4 steps** with custom or procedural 4-view camera rigs).
- **TA2MV (Wan 2.2 5B)**: Text + action-conditioned 4-view video generation (**81 frames** in **4 steps**).

---

## Model Zoo

Download the exported BF16 `safetensors` student checkpoints from [HuggingFace (`ToRealU/MultiLive`)](https://huggingface.co/ToRealU/MultiLive) into `release_checkpoints/`:

```bash
huggingface-cli download ToRealU/MultiLive --local-dir release_checkpoints
```

| Checkpoint | Base Backbone | Task / Resolution | Format | Use |
|---|---|---|---|---|
| [`multilive_t2mv_wan21_1.3b_81f.safetensors`](https://huggingface.co/ToRealU/MultiLive/blob/main/multilive_t2mv_wan21_1.3b_81f.safetensors) | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | 4-step T2MV (81f, 4-view, 832×480) | BF16 safetensors (3.4 GB) | Student Inference |
| [`multilive_ta2mv_wan22_5b.safetensors`](https://huggingface.co/ToRealU/MultiLive/blob/main/multilive_ta2mv_wan22_5b.safetensors) | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | 4-step TA2MV (Text + Action, 81f, 4-view, 832×480) | BF16 safetensors (13.4 GB) | Student Inference |

> Base VAE and T5 text encoders are automatically loaded from `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` / `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (or pass `--base-model /local/path`).

---

## Installation

```bash
conda create -n multilive python=3.12 -y
conda activate multilive

# Install PyTorch >= 2.8 (and matching torchvision if training) for your CUDA version, then:
pip install -e .
```

For multi-GPU training with Weights & Biases logging:
```bash
pip install -e ".[train]"
```

---

## Quickstart: Single-GPU Inference

Ready-to-run camera rigs, prompts, and action sequences are bundled under [`examples/`](examples/README.md) — no external dataset download is needed.

### 1. Text-to-Multi-View Video (T2MV, Wan 2.1 1.3B)

Generate a **4-view, 81-frame** synchronized video in 4 steps (~23 GiB VRAM on a single GPU):

```bash
python scripts/infer_t2mv.py \
  --checkpoint release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
  --camera-json examples/t2mv/cameras_4view.json \
  --prompt "A beautiful Islamic girl in traditional hijab and modest clothing offers the Dua prayer, standing gracefully in a serene mosque. She has a gentle and serene expression on her face as she raises her hands towards the sky, palms facing outward. Her hijab is a soft, flowing fabric in pastel colors, and she wears a simple, elegant abaya. The background includes intricate Arabic calligraphy and geometric patterns characteristic of Islamic architecture. The lighting is warm and inviting, casting soft shadows on the walls. The scene is captured in a medium close-up, focusing on her hands and face as she prays." \
  --frames 81 \
  --seed 45 \
  --output-dir outputs/demo_t2mv_4view_81f
```

Or run the bundled demo script or a **procedural 4-view orbit camera**:

```bash
# One-liner bundled example
bash examples/t2mv/run_example.sh

# Procedural 4-view horizontal orbit (no camera JSON needed)
python scripts/infer_t2mv.py \
  --checkpoint release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
  --camera-preset orbit --orbit-span-deg 90 \
  --prompt "A white horse galloping across a sunlit green meadow, dynamic tracking shot." \
  --frames 81 \
  --output-dir outputs/demo_t2mv_orbit
```

Outputs saved to `--output-dir`:
- `view_0.mp4`, ..., `view_3.mp4` (individual 832×480 view videos)
- `grid.mp4` (synchronized 2×2 multi-view grid)
- `metadata.json` (prompt, seed, timesteps, and runtime breakdown)

### 2. Text + Action-to-Multi-View Video (TA2MV, Wan 2.2 5B)

Generate an **action-conditioned 4-view, 81-frame** video directly from the bundled ocean example:

```bash
bash examples/ta2mv/run_example.sh
```

Or specify explicit prompt, action JSON, or constant-action shorthand (see [`examples/README.md`](examples/README.md) for the action vocabulary and camera JSON format):

```bash
# Explicit prompt + 81-frame (21-step) action JSON
python scripts/infer_ta2mv.py \
  --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
  --prompt "A character is swimming in the ocean towards a large rocky cliff, with the camera positioned at water level, capturing both above and below the surface." \
  --action-json examples/ta2mv/action_81f_ocean.json \
  --camera-json examples/ta2mv/cameras_4view.json \
  --seed 238 \
  --output-dir outputs/demo_ta2mv_ocean

# Quick constant-action shorthand
python scripts/infer_ta2mv.py \
  --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
  --prompt "A cozy sunlit cabin interior with wooden beams." \
  --action-text "forward look_left_slow" \
  --frames 81 \
  --camera-json examples/ta2mv/cameras_4view.json \
  --output-dir outputs/demo_ta2mv_custom
```

---

## Training

MultiLive training uses PyTorch FSDP2 (`torchrun`, PyTorch >= 2.8) and supports both fixed camera rigs (via JSON) and random multi-view camera sampling (via a scene directory structured as `<scene>/transforms.json` + `<scene>/images_4/*.png`). Note that the Model Zoo provides distilled student checkpoints for inference; running training requires supplying your own teacher checkpoints.

### 1. Train T2MV (Wan 2.1 1.3B)

```bash
MV_TEACHER_CKPT=path/to/mv_teacher.safetensors \
PROMPT_FILE=path/to/prompts.txt \
CAMERA_ROOT=path/to/camera_scenes \
NPROC_PER_NODE=8 \
bash scripts/train_t2mv.sh
```

To run a quick verification using the bundled example prompt and camera rig (no external dataset required):

```bash
MV_TEACHER_CKPT=path/to/mv_teacher.safetensors \
NPROC_PER_NODE=8 \
bash scripts/train_t2mv.sh \
  trainer.max_iter=10 \
  trainer.resume=false \
  log_config.name=smoke_t2mv_81f \
  log_config.wandb_mode=disabled
```

### 2. Train TA2MV (Wan 2.2 5B, Text + Action)

Prepare a JSONL dataset with `{"prompt": "...", "action_texts": [...]}` records (21 action steps for 81 frames; see `examples/ta2mv/examples.jsonl`), then launch:

```bash
TA2V_TEACHER_CKPT=path/to/wan22_ta2v_teacher.safetensors \
WAN22_MV_TEACHER_CKPT=path/to/wan22_mv_teacher.safetensors \
TA2MV_DATA_JSONL=examples/ta2mv/examples.jsonl \
CAMERA_JSON=examples/ta2mv/cameras_4view.json \
NPROC_PER_NODE=8 \
bash scripts/train_ta2mv.sh
```

### Exporting Training Checkpoints for Single-GPU Inference

Convert any saved FSDP DCP checkpoint (e.g. `checkpoints/0001000.net_model`) to a standalone BF16 `safetensors` file:

```bash
python scripts/export_checkpoint.py \
  --source outputs/multilive/t2mv_wan21_1_3b/t2mv_wan21_1_3b/checkpoints/0001000.net_model \
  --output release_checkpoints/student_export.safetensors \
  --dtype bfloat16
```

---

## Repository Structure

```text
MultiLive/
├── train.py                          # Multi-GPU FSDP training entry point
├── scripts/
│   ├── infer_t2mv.py                 # Standalone single-GPU 4-step T2MV inference
│   ├── infer_ta2mv.py                # Standalone single-GPU 4-step TA2MV inference
│   ├── export_checkpoint.py          # FSDP DCP / .ckpt -> BF16 safetensors converter
│   ├── train_t2mv.sh                 # T2MV training launcher
│   └── train_ta2mv.sh                # TA2MV training launcher
├── examples/
│   ├── README.md                     # Camera JSON & action sequence format guide
│   ├── t2mv/                         # 4-view & orbit camera rigs, example prompt
│   └── ta2mv/                        # 4-view camera rig, 81-frame action JSON & JSONL
├── multilive/
│   ├── networks/Wan/                 # Wan backbone, PRoPE, WanMVSelfCrossProcessor, Action attention
│   ├── networks/WanI2V/              # Wan 2.2 WanTA & WanMVImage networks
│   ├── methods/distribution_matching/# DMD2 base, DualTeacherDMD2Model, TA2MVModel, mv_layout
│   ├── datasets/                     # Text/camera & JSONL action dataloaders
│   ├── configs/experiments/          # t2mv_wan21_1_3b.py & ta2mv_wan22_5b.py
│   └── utils/                        # Camera normalization, safetensors loading, FSDP/checkpointer
├── assets/                           # Teaser and pipeline figures
└── tests/                            # Fast CPU unit tests
```

---

## Acknowledgements

This codebase builds upon [NVIDIA FastGen](https://github.com/NVlabs/FastGen) (Apache-2.0). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for third-party license notices. We thank the authors for releasing their framework.

## Citation

```bibtex
@article{niu2026multilive,
  title   = {MultiLive: On-Policy Distillation of Video and Multi-View Priors for Multi-View Video Generation},
  author  = {Niu, Yifan and Sun, Yang-Tian and Feng, Haoran and Sheng, Lu and Cao, Yan-Pei and Huang, Zehuan},
  journal = {arXiv preprint arXiv:2612.33958},
  year    = {2026}
}
```
