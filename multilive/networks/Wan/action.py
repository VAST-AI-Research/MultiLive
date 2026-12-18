"""Frame-aligned action-text cross-attention layers for TA2MV."""

import torch
from torch import nn
from torch.nn import functional as F
from diffusers.models.normalization import FP32LayerNorm


class FrameAlignedActionCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Dropout(0.0)])

    def forward(self, hidden_states, action_tokens, time_ids):
        batch, length, dim = hidden_states.shape
        if action_tokens.ndim not in (4, 5) or action_tokens.shape[0] != batch:
            raise ValueError("Action tokens must have shape [B,T,K,D] or [B,T,V,K,D]")
        if time_ids.ndim == 1:
            time_ids = time_ids[None].expand(batch, -1)
        frames = time_ids.shape[1]
        if time_ids.shape[0] != batch or length % frames:
            raise ValueError("Action time IDs must match the packed latent frames")
        indices = time_ids.to(device=action_tokens.device, dtype=torch.long)
        batch_ids = torch.arange(batch, device=indices.device)[:, None]
        if action_tokens.ndim == 5:
            views = action_tokens.shape[2]
            if frames != action_tokens.shape[1] * views:
                raise ValueError("Per-view actions require a full time-major [T*V] frame layout")
            expected = torch.arange(action_tokens.shape[1], device=indices.device).repeat_interleave(views)
            if not torch.equal(indices, expected[None].expand(batch, -1)):
                raise ValueError("Per-view action time IDs must follow time-major view order")
            view_ids = torch.arange(frames, device=indices.device) % views
            tokens = action_tokens[batch_ids, indices, view_ids[None]]
        else:
            # Shared control or single-view video branch.
            tokens = action_tokens[batch_ids, indices]
        queries = hidden_states.reshape(batch * frames, length // frames, dim)
        tokens = tokens.reshape(batch * frames, action_tokens.shape[-2], dim)
        query = self.norm_q(self.to_q(queries)).unflatten(-1, (self.heads, -1))
        key = self.norm_k(self.to_k(tokens)).unflatten(-1, (self.heads, -1))
        value = self.to_v(tokens).unflatten(-1, (self.heads, -1))
        output = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            dropout_p=0.0, is_causal=False,
        ).transpose(1, 2).flatten(2).type_as(queries)
        return self.to_out[1](self.to_out[0](output)).reshape(batch, length, dim)


def install_action_layers(transformer, blocks=range(15)):
    """Install frame-aligned action cross-attention blocks onto Wan transformer layers."""
    for index in blocks:
        block = transformer.blocks[index]
        dim = block.scale_shift_table.shape[-1]
        with torch.device(block.scale_shift_table.device):
            block.attn_action = FrameAlignedActionCrossAttention(dim, transformer.config.num_attention_heads)
            block.norm_action = FP32LayerNorm(dim, 1e-6, elementwise_affine=True)
        nn.init.zeros_(block.attn_action.to_out[0].weight)
        nn.init.zeros_(block.attn_action.to_out[0].bias)
