#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export a MultiLive FSDP DCP directory or Lightning .ckpt to a single BF16 .safetensors file.

Example:
    python scripts/export_checkpoint.py \
        --source path/to/checkpoints/0001000.net_model \
        --output release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from safetensors.torch import save_file

from multilive.utils.mv_checkpoint import load_transformer_state_dict


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Input DCP directory (.net_model) or .ckpt/.pth/.safetensors")
    parser.add_argument("--output", required=True, help="Output .safetensors path")
    parser.add_argument("--dtype", default="bfloat16", choices=tuple(DTYPE_MAP.keys()))
    parser.add_argument("--expected-tensors", type=int, default=None, help="Optional assertion on total tensor count")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    target_dtype = DTYPE_MAP[args.dtype]
    state = load_transformer_state_dict(args.source)
    if args.expected_tensors is not None and len(state) != args.expected_tensors:
        raise ValueError(f"Expected {args.expected_tensors} tensors, got {len(state)}")

    cast_state: dict[str, torch.Tensor] = {}
    adapter_count = 0
    action_count = 0
    total_params = 0
    for key in sorted(state.keys()):
        tensor = state[key].detach().cpu().contiguous()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=target_dtype)
        cast_state[key] = tensor
        total_params += tensor.numel()
        if ".attn1.processor." in key:
            adapter_count += 1
        if "action" in key:
            action_count += 1

    tmp_path = output.with_suffix(".safetensors.tmp")
    metadata = {"format": "pt"}
    save_file(cast_state, str(tmp_path), metadata=metadata)
    tmp_path.replace(output)

    size_mb = output.stat().st_size / (1024 * 1024)
    digest = sha256_file(output)
    summary = {
        "output": str(output),
        "dtype": args.dtype,
        "tensor_count": len(cast_state),
        "adapter_tensor_count": adapter_count,
        "action_tensor_count": action_count,
        "total_parameters": total_params,
        "size_mb": round(size_mb, 2),
        "sha256": digest,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
