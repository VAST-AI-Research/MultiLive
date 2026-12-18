#!/usr/bin/env bash
set -euo pipefail

# MultiLive T2MV (Wan 2.1 1.3B, 4-view) training launcher.
# Override any variable via the environment or pass extra config overrides as CLI args.

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WAN21_MODEL_PATH="${WAN21_MODEL_PATH:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
MV_TEACHER_CKPT="${MV_TEACHER_CKPT:?Set MV_TEACHER_CKPT to your static multi-view image teacher checkpoint}"
PROMPT_FILE="${PROMPT_FILE:-examples/t2mv/prompts.txt}"
CAMERA_JSON="${CAMERA_JSON:-examples/t2mv/cameras_4view.json}"
CAMERA_ROOT="${CAMERA_ROOT:-}"

export WAN21_MODEL_PATH MV_TEACHER_CKPT PROMPT_FILE CAMERA_JSON CAMERA_ROOT

EXTRA_ARGS=()
if [[ $# -gt 0 ]]; then
  if [[ "$1" == "-" ]]; then
    EXTRA_ARGS=("$@")
  else
    EXTRA_ARGS=("-" "$@")
  fi
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" train.py \
  --config=multilive/configs/experiments/t2mv_wan21_1_3b.py \
  "${EXTRA_ARGS[@]}"
