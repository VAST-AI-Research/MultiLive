# SPDX-License-Identifier: Apache-2.0
"""Multi-view time-major / view-major latent layout utilities."""

from __future__ import annotations

from collections.abc import Sequence

import torch


DEFAULT_NUM_VIEWS = 4
DEFAULT_NUM_LATENT_FRAMES = 21


def validate_time_major_input_shape(
    input_shape: Sequence[int],
    *,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> tuple[int, int, int, int]:
    """Validate a configured [C, T*V, H, W] multi-view latent shape."""
    if num_views < 1:
        raise ValueError(f"num_views must be positive, got {num_views}")
    if num_latent_frames < 1:
        raise ValueError(f"num_latent_frames must be positive, got {num_latent_frames}")
    shape = tuple(int(dim) for dim in input_shape)
    if len(shape) != 4 or any(dim < 1 for dim in shape):
        raise ValueError(f"Expected positive input_shape=[C, T*V, H, W], got {list(input_shape)}")
    expected = num_latent_frames * num_views
    if shape[1] != expected:
        raise ValueError(
            f"input_shape[1] must equal num_latent_frames * num_views ({expected}), got {shape[1]}"
        )
    return shape


def validate_time_major_layout(
    x: torch.Tensor,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> None:
    """Validate a time-major [B, C, T*V, H, W] tensor layout."""
    if x.ndim != 5:
        raise ValueError(f"Expected a 5D tensor, got shape={tuple(x.shape)}")
    expected = num_views * num_latent_frames
    if x.shape[2] != expected:
        raise ValueError(f"Expected total_frames={expected}, got {x.shape[2]}")


def reshape_time_major_to_tv(
    x: torch.Tensor,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> torch.Tensor:
    """Reshape time-major [B, C, T*V, H, W] latents to [B, C, T, V, H, W]."""
    validate_time_major_layout(x, num_views=num_views, num_latent_frames=num_latent_frames)
    batch_size, channels, _, height, width = x.shape
    return x.reshape(batch_size, channels, num_latent_frames, num_views, height, width)


def resolve_mv_teacher_time_indices(
    mode: str,
    num_latent_frames: int,
    *,
    iteration: int | None = None,
    random_seed: int = 42,
) -> tuple[int, ...]:
    """Resolve latent time indices supervised by the multi-view image teacher."""
    if num_latent_frames < 1:
        raise ValueError(f"num_latent_frames must be >= 1, got {num_latent_frames}")
    if mode == "first":
        return (0,)
    if mode == "all":
        return tuple(range(num_latent_frames))
    if mode == "first_plus_random":
        if num_latent_frames < 2:
            raise ValueError("first_plus_random requires num_latent_frames >= 2")
        if iteration is None or iteration < 0:
            raise ValueError(f"first_plus_random requires non-negative iteration, got {iteration}")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(random_seed) + int(iteration))
        later_idx = 1 + int(torch.randint(num_latent_frames - 1, (1,), generator=gen).item())
        return (0, later_idx)
    raise ValueError(f"Unsupported mv_teacher_time_mode: {mode!r}")


def select_time_slices_from_time_major(
    x: torch.Tensor,
    time_indices: Sequence[int],
    *,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> torch.Tensor:
    """Select latent time slices from [B, C, T*V, H, W] -> [K*B, C, V, H, W]."""
    x_tv = reshape_time_major_to_tv(x, num_views=num_views, num_latent_frames=num_latent_frames)
    indices = [int(i) for i in time_indices]
    if not indices or any(i < 0 or i >= num_latent_frames for i in indices):
        raise ValueError(f"Invalid time_indices {indices} for num_latent_frames={num_latent_frames}")
    batch_size, channels, _, _, height, width = x_tv.shape
    selected = x_tv[:, :, indices, :, :, :]
    return selected.permute(2, 0, 1, 3, 4, 5).reshape(len(indices) * batch_size, channels, num_views, height, width)


def reshape_time_major_to_view_major(
    x: torch.Tensor,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> torch.Tensor:
    """Reshape time-major [B, C, T*V, H, W] latents into per-view [B*V, C, T, H, W]."""
    x_tv = reshape_time_major_to_tv(x, num_views=num_views, num_latent_frames=num_latent_frames)
    batch_size, channels, _, _, height, width = x_tv.shape
    return x_tv.permute(0, 3, 1, 2, 4, 5).reshape(batch_size * num_views, channels, num_latent_frames, height, width)


def reshape_view_major_to_time_major(
    x: torch.Tensor,
    batch_size: int,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
) -> torch.Tensor:
    """Reshape per-view [B*V, C, T, H, W] latents back to time-major [B, C, T*V, H, W]."""
    if x.ndim != 5:
        raise ValueError(f"Expected a 5D tensor, got shape={tuple(x.shape)}")
    channels, total_t, height, width = x.shape[1:]
    if x.shape[0] != batch_size * num_views or total_t != num_latent_frames:
        raise ValueError(
            f"Shape mismatch: got {tuple(x.shape)} for batch_size={batch_size}, "
            f"num_views={num_views}, num_latent_frames={num_latent_frames}"
        )
    return (
        x.reshape(batch_size, num_views, channels, num_latent_frames, height, width)
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(batch_size, channels, num_latent_frames * num_views, height, width)
    )


def make_time_major_frame_ids(
    batch_size: int,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create [B, T*V] time-major frame IDs: [0..0, 1..1, ..., T-1..T-1]."""
    frame_ids = torch.arange(num_latent_frames, device=device, dtype=torch.long).repeat_interleave(num_views)
    return frame_ids.unsqueeze(0).expand(batch_size, -1).contiguous()


def make_video_branch_frame_ids(
    batch_size: int,
    num_views: int = DEFAULT_NUM_VIEWS,
    num_latent_frames: int = DEFAULT_NUM_LATENT_FRAMES,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create [B*V, T] monotonic frame IDs for single-view video forwards."""
    frame_ids = torch.arange(num_latent_frames, device=device, dtype=torch.long)
    return frame_ids.unsqueeze(0).expand(batch_size * num_views, -1).contiguous()


def apply_mv_noise_correlation(
    noise: torch.Tensor,
    *,
    rho: float,
    num_views: int,
    num_latent_frames: int,
) -> torch.Tensor:
    """Apply variance-preserving cross-view Gaussian correlation to [B, C, T*V, H, W] noise."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"Noise correlation rho must be in [0, 1], got {rho}")
    if rho == 0.0:
        return noise
    if noise.ndim != 5:
        raise ValueError(f"Expected 5D [B, C, T*V, H, W] noise, got shape={tuple(noise.shape)}")

    noise_tv = reshape_time_major_to_tv(noise, num_views=num_views, num_latent_frames=num_latent_frames)
    shared = torch.randn(
        noise_tv.shape[0],
        noise_tv.shape[1],
        noise_tv.shape[2],
        1,
        noise_tv.shape[4],
        noise_tv.shape[5],
        device=noise.device,
        dtype=noise.dtype,
    )
    if rho >= 1.0:
        return shared.expand_as(noise_tv).reshape_as(noise)
    independent_scale = (1.0 - rho * rho) ** 0.5
    return (rho * shared + independent_scale * noise_tv).reshape_as(noise)


def apply_mv_noise_correlation(
    noise: torch.Tensor,
    *,
    rho: float,
    num_views: int,
    num_latent_frames: int,
) -> torch.Tensor:
    """Apply variance-preserving cross-view Gaussian correlation to [B, C, T*V, H, W] noise."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"Noise correlation rho must be in [0, 1], got {rho}")
    if rho == 0.0:
        return noise
    if noise.ndim != 5:
        raise ValueError(f"Expected 5D [B, C, T*V, H, W] noise, got shape={tuple(noise.shape)}")

    noise_tv = reshape_time_major_to_tv(noise, num_views=num_views, num_latent_frames=num_latent_frames)
    shared = torch.randn(
        noise_tv.shape[0],
        noise_tv.shape[1],
        noise_tv.shape[2],
        1,
        noise_tv.shape[4],
        noise_tv.shape[5],
        device=noise.device,
        dtype=noise.dtype,
    )
    if rho >= 1.0:
        return shared.expand_as(noise_tv).reshape_as(noise)
    independent_scale = (1.0 - rho * rho) ** 0.5
    return (rho * shared + independent_scale * noise_tv).reshape_as(noise)
