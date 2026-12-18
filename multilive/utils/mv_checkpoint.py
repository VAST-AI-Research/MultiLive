# SPDX-License-Identifier: Apache-2.0
"""Clean checkpoint loading utilities for MultiLive models and teachers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file


_TRANSFORMER_PREFIXES = (
    "module.",
    "_orig_mod.",
    "model.",
    "net.",
    "transformer.",
    "pipe.dit.",
    "dit.",
)


def strip_known_prefixes(key: str, prefixes: tuple[str, ...] = _TRANSFORMER_PREFIXES) -> str:
    """Strip common wrapper prefixes so state-dict keys match WanTransformer3DModel."""
    stripped = key
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix) :]
                changed = True
                break
    return stripped


def _extract_raw_state_dict(payload: Any, _depth: int = 0) -> Mapping[str, torch.Tensor]:
    if _depth > 4:
        raise ValueError("Exceeded max nesting depth while searching for tensor state_dict")
    if isinstance(payload, Mapping):
        for container_key in ("state_dict", "model", "net", "transformer"):
            nested = payload.get(container_key)
            if isinstance(nested, Mapping):
                if any(torch.is_tensor(v) for v in nested.values()):
                    return nested
                try:
                    return _extract_raw_state_dict(nested, _depth=_depth + 1)
                except ValueError:
                    continue
        if any(torch.is_tensor(v) for v in payload.values()):
            return payload
        if "iteration" in payload and "model" not in payload and "state_dict" not in payload:
            raise ValueError(
                "This .pth file only stores FSDP training metadata (no model weights). "
                "Pass the corresponding DCP directory (e.g. checkpoints/0001000.net_model) instead."
            )
    raise ValueError("Could not find a tensor state_dict in the checkpoint payload")


def load_transformer_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a Wan transformer state_dict from .safetensors, .ckpt/.pth, or a DCP directory.

    The recommended open-source format is a single BF16 ``.safetensors`` file
    containing the transformer keys directly (e.g. ``patch_embedding.weight``,
    ``blocks.0.attn1.to_q.weight``, ``blocks.0.attn1.processor.to_q_cross.weight``).
    """
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    if ckpt_path.is_dir():
        import torch.distributed.checkpoint as dcp

        reader = dcp.FileSystemReader(str(ckpt_path))
        metadata = reader.read_metadata()
        raw_state: dict[str, torch.Tensor] = {}
        for key, item in metadata.state_dict_metadata.items():
            if hasattr(item, "size") and hasattr(item, "properties"):
                raw_state[key] = torch.empty(item.size, dtype=item.properties.dtype)
        import inspect

        load_kwargs = {"storage_reader": reader}
        if "no_dist" in inspect.signature(dcp.load).parameters:
            load_kwargs["no_dist"] = True
        dcp.load(raw_state, **load_kwargs)
    elif ckpt_path.suffix == ".safetensors":
        raw_state = load_file(str(ckpt_path), device="cpu")
    else:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_state = dict(_extract_raw_state_dict(payload))

    # If a multi-component wrapper checkpoint includes explicit transformer.* keys, restrict to those.
    transformer_prefixed = [
        k for k in raw_state.keys()
        if k.startswith(("transformer.", "model.transformer.", "net.transformer."))
    ]
    source_items = (
        [(k, raw_state[k]) for k in transformer_prefixed]
        if transformer_prefixed
        else list(raw_state.items())
    )

    normalized: dict[str, torch.Tensor] = {}
    skip_substrings = ("vae.", "text_encoder.", "image_encoder.", "optimizer")
    skip_exact = {"latent_sampling_counter", "latents_mean", "latents_std", "timesteps"}
    for key, value in source_items:
        if not torch.is_tensor(value):
            continue
        if key in skip_exact or any(skip in key for skip in skip_substrings):
            continue
        clean_key = strip_known_prefixes(key)
        if clean_key in skip_exact:
            continue
        normalized[clean_key] = value
    if not normalized:
        raise ValueError(f"No transformer tensors found in checkpoint: {ckpt_path}")
    return normalized


def extract_mv_adapter_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract only the multi-view attention processor tensors from a full state dict."""
    adapter = {key: value for key, value in state.items() if ".attn1.processor." in key}
    if not adapter:
        raise ValueError("No multi-view adapter tensors ('.attn1.processor.') found in state dict")
    return adapter


def load_state_into_transformer(
    module: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> None:
    """Load normalized transformer weights into a Wan network wrapper or transformer."""
    target = module.transformer if hasattr(module, "transformer") else module
    has_meta = any(p.is_meta for p in target.parameters())
    target.load_state_dict(state, strict=strict, assign=has_meta)
