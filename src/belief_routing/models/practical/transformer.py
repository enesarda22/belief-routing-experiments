"""Transformer used in the practical-model experiments."""

from __future__ import annotations

import torch
from torch import nn

from .rope import RoPEAttention


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.scale


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(
            torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x)
        )


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, L: int, d_hidden: int,
                 rope_theta=10000.0, rope_position_scale=1.0, rope_rotary_dim=None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPEAttention(d_model, n_heads, L, rope_theta,
                                  position_scale=rope_position_scale,
                                  rotary_dim=rope_rotary_dim)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerBlockModel(nn.Module):
    """A stack of practical Transformer blocks for sequence regression."""

    def __init__(
        self,
        d_model: int = 8,
        n_heads: int = 2,
        L: int = 116,
        d_hidden: int = 18,
        n_layers: int = 2,
        d_in: int = 3,
        d_out: int = 1,
        rope_theta=10000.0,
        rope_position_scale=1.0,
        rope_rotary_dim=None,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.emb = nn.Linear(d_in, d_model, bias=True)
        self.blocks = nn.ModuleList(
            [LlamaBlock(d_model, n_heads, L, d_hidden, rope_theta,
                        rope_position_scale, rope_rotary_dim) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, d_out)
        self.d_model = d_model
        self.n_heads = n_heads
        self.L = L
        self.d_hidden = d_hidden
        self.n_layers = n_layers

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.emb(z)
        for block in self.blocks:
            x = block(x)
        out = self.readout(self.norm_out(x))
        return out.squeeze(-1) if self.d_out == 1 else out
