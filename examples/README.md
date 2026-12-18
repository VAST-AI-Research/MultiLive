# MultiLive Inference Examples

This directory contains ready-to-run camera rigs, prompts, and action sequences for both **T2MV** (Wan 2.1 1.3B) and **TA2MV** (Wan 2.2 5B).

## 1. Text-to-Multi-View Video (`examples/t2mv/`)

| File | Description |
|---|---|
| `cameras_4view.json` | Standard 4-view camera rig (recommended default, 832x480) |
| `cameras_orbit_4view.json` | Synthetic 4-view horizontal orbit template (-30 to +30 deg) |
| `prompts.txt` | Curated default text prompt (81-frame 4-view example, seed 45) |
| `run_example.sh` | One-line demo runner |

### Quick Commands

```bash
# 4-view, 81-frame generation (default)
python scripts/infer_t2mv.py \
  --checkpoint release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
  --camera-json examples/t2mv/cameras_4view.json \
  --prompt "A beautiful Islamic girl in traditional hijab and modest clothing offers the Dua prayer, standing gracefully in a serene mosque. She has a gentle and serene expression on her face as she raises her hands towards the sky, palms facing outward. Her hijab is a soft, flowing fabric in pastel colors, and she wears a simple, elegant abaya. The background includes intricate Arabic calligraphy and geometric patterns characteristic of Islamic architecture. The lighting is warm and inviting, casting soft shadows on the walls. The scene is captured in a medium close-up, focusing on her hands and face as she prays." \
  --frames 81 \
  --seed 45 \
  --output-dir outputs/demo_4view_81f

# Procedural custom 4-view orbit camera (no camera JSON required)
python scripts/infer_t2mv.py \
  --checkpoint release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
  --camera-preset orbit --orbit-span-deg 90 \
  --prompt "A dramatic iceberg looming in moonlit Arctic waters." \
  --frames 81 \
  --output-dir outputs/demo_orbit
```

## 2. Text+Action-to-Multi-View Video (`examples/ta2mv/`)

| File | Description |
|---|---|
| `cameras_4view.json` | Standard 4-view camera rig for TA2MV |
| `action_81f_ocean.json` | 21-step (81 RGB frames) forward-left swimming + gentle left/up look sequence |
| `examples.jsonl` | Paired `(prompt, seed, action_texts)` example record |
| `run_example.sh` | One-line demo runner |

### Quick Commands

```bash
# Run directly from paired examples.jsonl (81-frame ocean swimming case)
python scripts/infer_ta2mv.py \
  --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
  --example-jsonl examples/ta2mv/examples.jsonl --example-index 0 \
  --camera-json examples/ta2mv/cameras_4view.json \
  --output-dir outputs/demo_ta2mv_ocean

# Or pass explicit prompt + action JSON
python scripts/infer_ta2mv.py \
  --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
  --prompt "A character is swimming in the ocean towards a large rocky cliff, with the camera positioned at water level, capturing both above and below the surface." \
  --action-json examples/ta2mv/action_81f_ocean.json \
  --camera-json examples/ta2mv/cameras_4view.json \
  --seed 238 \
  --output-dir outputs/demo_ta2mv_ocean
```

## Input Format Reference

### Camera JSON (`cameras_*.json`)
Either a list of `V >= 2` camera objects (OpenGL world-to-camera `w2c` 4x4 matrix and normalized 3x3 intrinsics `K` with `fx/W, fy/H, cx/W, cy/H`):
```json
[
  {
    "w2c": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    "K":   [[0.456, 0, 0.5], [0, 0.809, 0.5], [0, 0, 1]]
  },
  {
    "w2c": [[0.866, 0, 0.5, -0.5], [0, 1, 0, 0], [-0.5, 0, 0.866, 0.134], [0, 0, 0, 1]],
    "K":   [[0.456, 0, 0.5], [0, 0.809, 0.5], [0, 0, 1]]
  }
]
```
Or a Nerfstudio-style `transforms.json` dict containing `w`, `h`, `fl_x`, `fl_y`, `cx`, `cy`, and `frames[*].transform_matrix`.
Cameras are automatically normalized using `center_max_radius` inside the inference and training pipelines.

### Action JSON (`action_*.json`)
A JSON list of strings with one action description per **latent time step** (`T = (frames - 1) // 4 + 1`, i.e. `T=21` for 81 frames). Composable tokens include:
- Movement: `idle`, `forward`, `backward`, `move_left`, `move_right`
- Camera look: `look_left`, `look_right`, `look_up`, `look_down` (with optional `_slow` / `_fast` suffixes)
