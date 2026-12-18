#!/usr/bin/env bash
set -euo pipefail

# MultiLive TA2MV (Wan 2.2 5B, 4-view, text+action) training launcher.
# Override any variable via the environment or pass extra config overrides as CLI args.

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WAN22_MODEL_PATH="${WAN22_MODEL_PATH:-Wan-AI/Wan2.2-TI2V-5B-Diffusers}"
TA2V_TEACHER_CKPT="${TA2V_TEACHER_CKPT:?Set TA2V_TEACHER_CKPT to the Wan 2.2 TA2V safetensors checkpoint}"
WAN22_MV_TEACHER_CKPT="${WAN22_MV_TEACHER_CKPT:?Set WAN22_MV_TEACHER_CKPT to the Wan 2.2 MV teacher safetensors checkpoint}"
TA2MV_DATA_JSONL="${TA2MV_DATA_JSONL:-examples/ta2mv/examples.jsonl}"
CAMERA_JSON="${CAMERA_JSON:-examples/ta2mv/cameras_4view.json}"

export WAN22_MODEL_PATH TA2V_TEACHER_CKPT WAN22_MV_TEACHER_CKPT TA2MV_DATA_JSONL CAMERA_JSON

EXTRA_ARGS=()
if [[ $# -gt 0 ]]; then
  if [[ "$1" == "-" ]]; then
    EXTRA_ARGS=("$@")
  else
    EXTRA_ARGS=("-" "$@")
  fi
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" train.py \
  --config=multilive/configs/experiments/ta2mv_wan22_5b.py \
  "${EXTRA_ARGS[@]}"
