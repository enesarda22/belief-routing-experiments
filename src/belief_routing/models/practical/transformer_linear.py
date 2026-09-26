"""Practical Transformer ablation with softmax replaced by linear weights."""

from __future__ import annotations

import torch
import torch.nn as nn

from .rope import RoPEAttention
from .transformer import RMSNorm, SwiGLU


class LlamaLinearBlock(nn.Module):
    """Transformer block with unnormalized attention weights."""

    def __init__(self, d_model: int, n_heads: int, L: int, d_hidden: int,
                 rope_theta=10000.0, rope_position_scale=1.0,
                 rope_rotary_dim=None) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPEAttention(d_model, n_heads, L, rope_theta, linear=True,
                                  position_scale=rope_position_scale,
                                  rotary_dim=rope_rotary_dim)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_hidden)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        e = e + self.attn(self.norm1(e))
        return e + self.mlp(self.norm2(e))


class TransformerLinearBlockModel(nn.Module):
    """Transformer whose attention uses unnormalized query-key scores."""

    def __init__(self, d_model: int = 8, n_heads: int = 2, L: int = 116,
                 d_hidden: int = 18, n_layers: int = 2, d_in: int = 3,
                 d_out: int = 1, rope_theta=10000.0,
                 rope_position_scale=1.0, rope_rotary_dim=None) -> None:
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.emb = nn.Linear(d_in, d_model, bias=True)
        self.blocks = nn.ModuleList([
            LlamaLinearBlock(d_model, n_heads, L, d_hidden, rope_theta,
                             rope_position_scale, rope_rotary_dim)
            for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, d_out)
        self.d_model, self.n_heads, self.L = d_model, n_heads, L
        self.d_hidden, self.n_layers = d_hidden, n_layers

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e = self.emb(z)
        for block in self.blocks:
            e = block(e)
        out = self.readout(self.norm_out(e))
        return out.squeeze(-1) if self.d_out == 1 else out
