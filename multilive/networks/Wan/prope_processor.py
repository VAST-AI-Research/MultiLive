# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PRoPE geometry helpers used by Wan multi-view attention processors."""

from __future__ import annotations

from functools import partial
from typing import Callable

import torch


def _apply_block_diagonal(
    feats: torch.Tensor,
    func_size_pairs: list[tuple[Callable[[torch.Tensor], torch.Tensor], int]],
) -> torch.Tensor:
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes)
    x_blocks = torch.split(feats, block_sizes, dim=-1)
    out = torch.cat([func(x_block) for func, x_block in zip(funcs, x_blocks)], dim=-1)
    assert out.shape == feats.shape
    return out


def _invert_se3(transforms: torch.Tensor) -> torch.Tensor:
    assert transforms.shape[-2:] == (4, 4)
    r_inv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = r_inv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", r_inv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_k(ks: torch.Tensor) -> torch.Tensor:
    assert ks.shape[-2:] == (3, 3)
    out = torch.zeros(ks.shape[:-2] + (4, 4), device=ks.device, dtype=ks.dtype)
    out[..., :3, :3] = ks
    out[..., 3, 3] = 1.0
    return out


def _invert_k(ks: torch.Tensor) -> torch.Tensor:
    assert ks.shape[-2:] == (3, 3)
    if (ks[..., 0, 0].abs() < 1e-8).any() or (ks[..., 1, 1].abs() < 1e-8).any():
        raise ValueError("Camera intrinsics contain zero or near-zero focal length")
    out = torch.zeros_like(ks)
    out[..., 0, 0] = 1.0 / ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / ks[..., 1, 1]
    out[..., 0, 2] = -ks[..., 0, 2] / ks[..., 0, 0]
    out[..., 1, 2] = -ks[..., 1, 2] / ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out


def _apply_tiled_projmat(
    feats: torch.Tensor,
    matrix: torch.Tensor,
    total_frames: int,
) -> torch.Tensor:
    batch, num_heads, seq_len, feat_dim = feats.shape
    cameras = matrix.shape[1]
    d = matrix.shape[-1]
    assert matrix.shape == (batch, cameras, d, d)
    assert total_frames >= cameras and total_frames % cameras == 0, (
        f"Invalid total_frames {total_frames} for cameras {cameras}"
    )
    assert seq_len % total_frames == 0, f"Invalid seq_len {seq_len} for total_frames {total_frames}"
    assert feat_dim % d == 0
    time_steps = total_frames // cameras
    tokens_per_frame = seq_len // total_frames

    return torch.einsum(
        "bcij,bntcpkj->bntcpki",
        matrix,
        feats.reshape(batch, num_heads, time_steps, cameras, tokens_per_frame, feat_dim // d, d),
    ).reshape(feats.shape)


def _rope_apply_coeffs(
    feats: torch.Tensor,
    coeffs: tuple[torch.Tensor, torch.Tensor],
    inverse: bool = False,
) -> torch.Tensor:
    cos, sin = coeffs
    if cos.shape[2] != feats.shape[2]:
        n_repeats = feats.shape[2] // cos.shape[2]
        cos = cos.repeat(1, 1, n_repeats, 1)
        sin = sin.repeat(1, 1, n_repeats, 1)

    x_in, y_in = feats.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        [cos * x_in + sin * y_in, -sin * x_in + cos * y_in]
        if not inverse
        else [cos * x_in - sin * y_in, sin * x_in + cos * y_in],
        dim=-1,
    ).flatten(-2)


def _prepare_prope_apply_fns(
    head_dim: int,
    viewmats: torch.Tensor,
    ks: torch.Tensor | None,
    rope_coeffs: tuple[torch.Tensor, torch.Tensor],
    total_frames: int,
    use_prope: bool = True,
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    batch, cameras, _, _ = viewmats.shape

    if ks is not None:
        assert ks[0, 0, 0, 2] < 1.0, "Expected normalized intrinsics for PRoPE"
        p = torch.einsum("...ij,...jk->...ik", _lift_k(ks), viewmats)
        p_t = p.transpose(-1, -2)
        p_inv = torch.einsum("...ij,...jk->...ik", _invert_se3(viewmats), _lift_k(_invert_k(ks)))
    else:
        p = viewmats
        p_t = p.transpose(-1, -2)
        p_inv = _invert_se3(viewmats)

    assert p.shape == p_inv.shape == (batch, cameras, 4, 4)
    assert head_dim % 4 == 0

    inner_dim = head_dim // 5 * 4 if use_prope else head_dim
    if use_prope:
        transforms_q = [
            (partial(_rope_apply_coeffs, coeffs=rope_coeffs, inverse=True), inner_dim),
            (partial(_apply_tiled_projmat, matrix=p_t, total_frames=total_frames), head_dim - inner_dim),
        ]
        transforms_kv = [
            (partial(_rope_apply_coeffs, coeffs=rope_coeffs, inverse=True), inner_dim),
            (partial(_apply_tiled_projmat, matrix=p_inv, total_frames=total_frames), head_dim - inner_dim),
        ]
    else:
        transforms_q = [(partial(_rope_apply_coeffs, coeffs=rope_coeffs, inverse=True), head_dim)]
        transforms_kv = [(partial(_rope_apply_coeffs, coeffs=rope_coeffs, inverse=True), head_dim)]

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_fn_v = partial(_apply_block_diagonal, func_size_pairs=[(lambda x: x, inner_dim)])
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=[(lambda x: x, inner_dim)])
    return apply_fn_q, apply_fn_kv, apply_fn_v, apply_fn_o
