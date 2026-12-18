#!/usr/bin/env bash
set -euo pipefail

# Run 4-view 81-frame action-conditioned TA2MV inference with a single command.
CHECKPOINT="${CHECKPOINT:-release_checkpoints/multilive_ta2mv_wan22_5b.safetensors}"
BASE_MODEL="${WAN22_MODEL_PATH:-Wan-AI/Wan2.2-TI2V-5B-Diffusers}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/example_ta2mv}"

python scripts/infer_ta2mv.py \
  --checkpoint "${CHECKPOINT}" \
  --base-model "${BASE_MODEL}" \
  --example-jsonl examples/ta2mv/examples.jsonl \
  --example-index 0 \
  --camera-json examples/ta2mv/cameras_4view.json \
  --output-dir "${OUTPUT_DIR}"
