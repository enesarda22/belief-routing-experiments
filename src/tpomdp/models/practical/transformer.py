"""Transformer used in the practical-model experiments."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.scale


class MultiHeadCausalSoftmaxAttention(nn.Module):
    """Causal softmax attention over the most recent ``L`` tokens."""

    def __init__(self, d_model: int, n_heads: int, L: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.L = L
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.p = nn.Parameter(torch.zeros(n_heads, L))

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        batch, length, dim = e.shape
        heads, head_dim, window = self.n_heads, self.head_dim, self.L
        q = self.Wq(e).view(batch, length, heads, head_dim).transpose(1, 2)
        k = self.Wk(e).view(batch, length, heads, head_dim).transpose(1, 2)
        v = self.Wv(e).view(batch, length, heads, head_dim).transpose(1, 2)

        zeros = torch.zeros(
            batch, heads, window - 1, head_dim, device=e.device, dtype=e.dtype
        )
        k_window = torch.cat([zeros, k], dim=2).unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        v_window = torch.cat([zeros, v], dim=2).unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        scores = torch.einsum("bhtd,bhtjd->bhtj", q, k_window) / head_dim**0.5

        lag = torch.arange(window - 1, -1, -1, device=e.device)
        scores = scores + self.p[:, lag].view(1, heads, 1, window)
        time = torch.arange(length, device=e.device).view(length, 1)
        slot = torch.arange(window, device=e.device).view(1, window)
        valid = slot >= window - 1 - time
        scores = scores.masked_fill(~valid.view(1, 1, length, window), float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhtj,bhtjd->bhtd", weights, v_window)
        return self.Wo(out.transpose(1, 2).reshape(batch, length, dim))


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
    def __init__(self, d_model: int, n_heads: int, L: int, d_hidden: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadCausalSoftmaxAttention(d_model, n_heads, L)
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
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.emb = nn.Linear(d_in, d_model, bias=True)
        self.blocks = nn.ModuleList(
            [LlamaBlock(d_model, n_heads, L, d_hidden) for _ in range(n_layers)]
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
