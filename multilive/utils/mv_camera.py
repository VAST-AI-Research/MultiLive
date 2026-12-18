# SPDX-License-Identifier: Apache-2.0
"""Camera coordinate normalization utilities for multi-view generation."""

from __future__ import annotations

import torch


MV_CAMERA_NORMALIZATION_NONE = "none"
MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS = "center_max_radius"
SUPPORTED_MV_CAMERA_NORMALIZATIONS = (
    MV_CAMERA_NORMALIZATION_NONE,
    MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS,
)


def _validate_w2c_rig(w2c: torch.Tensor, *, eps: float) -> None:
    if w2c.ndim != 4 or w2c.shape[-2:] != (4, 4):
        raise ValueError(f"Expected [B, V, 4, 4] W2C matrices, got shape={tuple(w2c.shape)}")
    if w2c.shape[1] < 2:
        raise ValueError(f"Camera rig normalization requires at least 2 views, got {w2c.shape[1]}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")


def camera_centers_from_w2c(w2c: torch.Tensor) -> torch.Tensor:
    """Compute world-space camera centers C = -R^T t from [B, V, 4, 4] W2C matrices."""
    rot = w2c[..., :3, :3]
    trans = w2c[..., :3, 3]
    return -torch.matmul(rot.transpose(-1, -2), trans.unsqueeze(-1)).squeeze(-1)


def normalize_w2c_center_max_radius(w2c: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Center camera positions around their mean and scale max radius to 1.0."""
    _validate_w2c_rig(w2c, eps=eps)
    w2c_f = w2c.float()
    rot = w2c_f[..., :3, :3]
    centers = camera_centers_from_w2c(w2c_f)

    mean_center = centers.mean(dim=1, keepdim=True)
    centered = centers - mean_center
    radii = torch.linalg.norm(centered, dim=-1)
    max_radius = radii.max(dim=-1).values
    if bool((max_radius <= eps).any().item()):
        raise ValueError("Camera rig has degenerate zero radius; cannot normalize")

    normalized_centers = centered / max_radius.unsqueeze(-1).unsqueeze(-1)
    normalized_trans = -torch.matmul(rot, normalized_centers.unsqueeze(-1)).squeeze(-1)

    normalized = w2c_f.clone()
    normalized[..., :3, 3] = normalized_trans
    return normalized.to(dtype=w2c.dtype)


def normalize_w2c_camera_contract(w2c: torch.Tensor, mode: str, *, eps: float = 1e-6) -> torch.Tensor:
    """Apply the configured multi-view W2C camera normalization."""
    if mode == MV_CAMERA_NORMALIZATION_NONE:
        return w2c
    if mode == MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS:
        return normalize_w2c_center_max_radius(w2c, eps=eps)
    raise ValueError(
        f"Unsupported camera normalization mode: {mode!r}; expected one of {SUPPORTED_MV_CAMERA_NORMALIZATIONS}"
    )
