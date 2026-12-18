# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-view adapter attention processors for Wan transformers."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from einops import rearrange

from .prope_processor import (
    _apply_tiled_projmat,
    _invert_k,
    _invert_se3,
    _lift_k,
    _prepare_prope_apply_fns,
    _rope_apply_coeffs,
)


def _apply_wan_rotary_emb(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Wan rotary embeddings to [batch, seq, heads, head_dim] states."""
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


def _wan_rope_coeffs_head_major(
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return freqs_cos[..., 0::2].transpose(1, 2), freqs_sin[..., 1::2].transpose(1, 2)


def _wan_base_attention(
    attn: Attention,
    hidden_states: torch.Tensor,
    encoder_hidden_states: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Fallback to the original Wan attention path."""
    encoder_hidden_states_img = None
    if attn.add_k_proj is not None:
        image_context_length = encoder_hidden_states.shape[1] - 512
        encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
        encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states

    query = attn.to_q(hidden_states)
    key = attn.to_k(encoder_hidden_states)
    value = attn.to_v(encoder_hidden_states)

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    query = query.unflatten(2, (attn.heads, -1))
    key = key.unflatten(2, (attn.heads, -1))
    value = value.unflatten(2, (attn.heads, -1))

    if rotary_emb is not None:
        query = _apply_wan_rotary_emb(query, *rotary_emb)
        key = _apply_wan_rotary_emb(key, *rotary_emb)

    hidden_states_img = None
    if encoder_hidden_states_img is not None:
        key_img = attn.add_k_proj(encoder_hidden_states_img)
        key_img = attn.norm_added_k(key_img)
        value_img = attn.add_v_proj(encoder_hidden_states_img)

        key_img = key_img.unflatten(2, (attn.heads, -1))
        value_img = value_img.unflatten(2, (attn.heads, -1))

        hidden_states_img = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key_img.transpose(1, 2),
            value_img.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states_img = hidden_states_img.transpose(1, 2).flatten(2, 3)
        hidden_states_img = hidden_states_img.type_as(query)

    hidden_states = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
    )

    hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
    hidden_states = hidden_states.type_as(query)

    if hidden_states_img is not None:
        hidden_states = hidden_states + hidden_states_img

    hidden_states = attn.to_out[0](hidden_states)
    hidden_states = attn.to_out[1](hidden_states)
    return hidden_states


def _should_bypass_mv_adapter(
    adapter_enabled: bool,
    view_extrinsics: Optional[torch.Tensor],
    frame_ids: Optional[torch.Tensor],
    num_views: int,
) -> bool:
    """Return True when the processor should fall back to base Wan attention."""
    if not adapter_enabled:
        return True

    if view_extrinsics is not None and view_extrinsics.ndim >= 2 and view_extrinsics.shape[1] != num_views:
        return True

    if frame_ids is not None and frame_ids.ndim == 2 and frame_ids.shape[1] % num_views != 0:
        return True

    return False


class WanMVSelfCrossProcessor(nn.Module):
    """Inter-view attention plus all-view cross-view self attention."""

    def __init__(
        self,
        dim_head: int,
        num_heads: int,
        num_views: int,
        use_prope: bool = True,
        crossview_attention_mode: str = "full",
        eps: float = 1e-5,
    ):
        super().__init__()
        if crossview_attention_mode not in ("full", "same_time"):
            raise ValueError("crossview_attention_mode must be 'full' or 'same_time'")
        self.use_prope = use_prope
        self.num_views = num_views
        self.crossview_attention_mode = crossview_attention_mode
        self.adapter_enabled = True

        dim = dim_head * num_heads
        h_dim = w_dim = 2 * (dim_head // 6)
        self.t_dim = dim_head - h_dim - w_dim
        self.hw_dim = h_dim + w_dim
        self.t_cos_dim = self.t_dim // 2

        self.to_q_cross = nn.Linear(dim, dim, bias=True)
        self.to_k_cross = nn.Linear(dim, dim, bias=True)
        self.to_v_cross = nn.Linear(dim, dim, bias=True)
        self.norm_q_cross = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.norm_k_cross = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.to_out_crossview = nn.Linear(dim, dim, bias=True)

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        view_extrinsics: Optional[torch.Tensor] = None,
        view_intrinsics: Optional[torch.Tensor] = None,
        frame_ids: Optional[torch.Tensor] = None,
        adapter_enabled: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs

        if _should_bypass_mv_adapter(adapter_enabled, view_extrinsics, frame_ids, self.num_views):
            return _wan_base_attention(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        query_cv = self.norm_q_cross(self.to_q_cross(hidden_states))
        key_cv = self.norm_k_cross(self.to_k_cross(encoder_hidden_states))
        value_cv = self.to_v_cross(encoder_hidden_states)

        query_cv = query_cv.unflatten(2, (attn.heads, -1))
        key_cv = key_cv.unflatten(2, (attn.heads, -1))
        value_cv = value_cv.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            freqs_cos, freqs_sin = rotary_emb

            query_rope = _apply_wan_rotary_emb(query, freqs_cos, freqs_sin)
            key_rope = _apply_wan_rotary_emb(key, freqs_cos, freqs_sin)

            if view_extrinsics is None:
                raise ValueError("view_extrinsics is required")
            if frame_ids is None:
                raise ValueError("frame_ids is required")

            total_frames = frame_ids.shape[1]

            if self.use_prope:
                if view_intrinsics is not None:
                    p = torch.einsum("...ij,...jk->...ik", _lift_k(view_intrinsics), view_extrinsics)
                    p_t = p.transpose(-1, -2)
                    p_inv = torch.einsum(
                        "...ij,...jk->...ik",
                        _invert_se3(view_extrinsics),
                        _lift_k(_invert_k(view_intrinsics)),
                    )
                else:
                    p_t = view_extrinsics.transpose(-1, -2)
                    p_inv = _invert_se3(view_extrinsics)

                query_cv_heads = query_cv.transpose(1, 2)
                key_cv_heads = key_cv.transpose(1, 2)
                q_t = query_cv_heads[..., : self.t_dim]
                q_hw = query_cv_heads[..., self.t_dim :]
                k_t = key_cv_heads[..., : self.t_dim]
                k_hw = key_cv_heads[..., self.t_dim :]

                q_t = _apply_tiled_projmat(q_t, p_t, total_frames)
                k_t = _apply_tiled_projmat(k_t, p_inv, total_frames)

                cos, sin = _wan_rope_coeffs_head_major(freqs_cos, freqs_sin)
                hw_cos = cos[..., self.t_cos_dim :]
                hw_sin = sin[..., self.t_cos_dim :]
                q_hw = _rope_apply_coeffs(q_hw, (hw_cos, hw_sin), inverse=True)
                k_hw = _rope_apply_coeffs(k_hw, (hw_cos, hw_sin), inverse=True)

                query_cross = torch.cat([q_t, q_hw], dim=-1).transpose(1, 2)
                key_cross = torch.cat([k_t, k_hw], dim=-1).transpose(1, 2)
            else:
                query_cross = query_cv
                key_cross = key_cv

            value_cross = value_cv

            num_views = self.num_views
            num_latent_frames = total_frames // num_views
            batch = query_rope.shape[0]
            seq_len = query_rope.shape[1]
            tokens_per_frame = seq_len // total_frames

            q_inter = rearrange(
                query_rope,
                "b (t v hw) nh hd -> (b v) (t hw) nh hd",
                t=num_latent_frames,
                v=num_views,
                hw=tokens_per_frame,
            )
            k_inter = rearrange(
                key_rope,
                "b (t v hw) nh hd -> (b v) (t hw) nh hd",
                t=num_latent_frames,
                v=num_views,
                hw=tokens_per_frame,
            )
            v_inter = rearrange(
                value,
                "b (t v hw) nh hd -> (b v) (t hw) nh hd",
                t=num_latent_frames,
                v=num_views,
                hw=tokens_per_frame,
            )

            inter_out = F.scaled_dot_product_attention(
                q_inter.transpose(1, 2),
                k_inter.transpose(1, 2),
                v_inter.transpose(1, 2),
                dropout_p=0.0,
                is_causal=False,
            ).transpose(1, 2)
            inter_out = rearrange(
                inter_out,
                "(b v) (t hw) nh hd -> b (t v hw) nh hd",
                b=batch,
                v=num_views,
                t=num_latent_frames,
                hw=tokens_per_frame,
            )

            if self.crossview_attention_mode == "same_time":
                q_cross = rearrange(
                    query_cross,
                    "b (t v hw) nh hd -> (b t) (v hw) nh hd",
                    t=num_latent_frames,
                    v=num_views,
                    hw=tokens_per_frame,
                )
                k_cross = rearrange(
                    key_cross,
                    "b (t v hw) nh hd -> (b t) (v hw) nh hd",
                    t=num_latent_frames,
                    v=num_views,
                    hw=tokens_per_frame,
                )
                v_cross = rearrange(
                    value_cross,
                    "b (t v hw) nh hd -> (b t) (v hw) nh hd",
                    t=num_latent_frames,
                    v=num_views,
                    hw=tokens_per_frame,
                )
                cross_out = F.scaled_dot_product_attention(
                    q_cross.transpose(1, 2),
                    k_cross.transpose(1, 2),
                    v_cross.transpose(1, 2),
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)
                cross_out = rearrange(
                    cross_out,
                    "(b t) (v hw) nh hd -> b (t v hw) nh hd",
                    b=batch,
                    t=num_latent_frames,
                    v=num_views,
                    hw=tokens_per_frame,
                )
            else:
                cross_out = F.scaled_dot_product_attention(
                    query_cross.transpose(1, 2),
                    key_cross.transpose(1, 2),
                    value_cross.transpose(1, 2),
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)

            inter_final = inter_out.flatten(2, 3).type_as(hidden_states)
            inter_final = attn.to_out[0](inter_final)
            inter_final = attn.to_out[1](inter_final)

            cross_final = cross_out.flatten(2, 3).type_as(hidden_states)
            cross_final = self.to_out_crossview(cross_final)
            return inter_final + cross_final

        hidden_states = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    forward = __call__


class Wan22MVSelfCrossProcessor(WanMVSelfCrossProcessor):
    """Native Wan 2.2 TI2V-5B camera adapter processor.

    The mathematical attention layout is the same first-slice 4-view
    selfcross contract as the Wan 2.1 processor, but this class is deliberately
    versioned so an external 5B checkpoint cannot be silently loaded through
    the Wan 2.1 deployment path.  Its parameters have 3072-wide projections
    when installed on the TI2V-5B transformer.
    """

    adapter_format = "fastgen_wan22_ti2v5b_mv_selfcross_v1"

    def __init__(
        self,
        dim_head: int,
        num_heads: int,
        num_views: int,
        use_prope: bool = True,
        crossview_attention_mode: str = "full",
        # Keep the adapter normalization epsilon used by the native multi-view
        # selfcross implementation. The Wan 2.2 backbone itself uses 1e-6;
        # this adapter contract intentionally remains independent of it.
        eps: float = 1e-5,
    ):
        super().__init__(
            dim_head=dim_head,
            num_heads=num_heads,
            num_views=num_views,
            use_prope=use_prope,
            crossview_attention_mode=crossview_attention_mode,
            eps=eps,
        )


def set_mv_selfcross_processor(
    transformer,
    num_views: int,
    use_prope: bool = True,
    crossview_attention_mode: str = "full",
) -> None:
    """Replace attn1 processors with WanMVSelfCrossProcessor."""
    dim_head = transformer.config.attention_head_dim
    num_heads = transformer.blocks[0].attn1.heads
    first_param = next(transformer.parameters())
    device = first_param.device
    dtype = first_param.dtype
    for block in transformer.blocks:
        processor = WanMVSelfCrossProcessor(
            dim_head=dim_head,
            num_heads=num_heads,
            num_views=num_views,
            use_prope=use_prope,
            crossview_attention_mode=crossview_attention_mode,
        ).to(device=device, dtype=dtype)
        block.attn1.set_processor(processor)


def set_wan22_mv_selfcross_processor(
    transformer,
    num_views: int,
    use_prope: bool = True,
    crossview_attention_mode: str = "full",
) -> None:
    """Install the versioned Wan 2.2 TI2V-5B selfcross processor."""
    config = transformer.config
    expected = {
        "in_channels": 48,
        "out_channels": 48,
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "num_layers": 30,
        "ffn_dim": 14336,
    }
    mismatches = {
        key: {"expected": value, "actual": getattr(config, key, None)}
        for key, value in expected.items()
        if int(getattr(config, key, -1)) != value
    }
    if mismatches:
        raise ValueError(f"Wan 2.2 TI2V-5B MV processor requires native transformer config: {mismatches}")
    if num_views != 4:
        raise ValueError(f"Wan 2.2 TI2V-5B MV processor requires num_views=4, got {num_views}")
    dim_head = transformer.config.attention_head_dim
    num_heads = transformer.blocks[0].attn1.heads
    first_param = next(transformer.parameters())
    device = first_param.device
    dtype = first_param.dtype
    for block in transformer.blocks:
        processor = Wan22MVSelfCrossProcessor(
            dim_head=dim_head,
            num_heads=num_heads,
            num_views=num_views,
            use_prope=use_prope,
            crossview_attention_mode=crossview_attention_mode,
        ).to(device=device, dtype=dtype)
        block.attn1.set_processor(processor)
