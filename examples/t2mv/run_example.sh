#!/usr/bin/env bash
set -euo pipefail

# Run 4-view 81-frame T2MV inference with a single command.
CHECKPOINT="${CHECKPOINT:-release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors}"
BASE_MODEL="${WAN21_MODEL_PATH:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/example_t2mv}"

python scripts/infer_t2mv.py \
  --checkpoint "${CHECKPOINT}" \
  --base-model "${BASE_MODEL}" \
  --camera-json examples/t2mv/cameras_4view.json \
  --prompt-file examples/t2mv/prompts.txt \
  --max-prompts 1 \
  --frames 81 \
  --seed 45 \
  --output-dir "${OUTPUT_DIR}"
