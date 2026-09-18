"""Practical Transformer ablation with softmax replaced by linear weights."""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import (MultiHeadCausalSoftmaxAttention, RMSNorm, SwiGLU)


class MultiHeadCausalLinearAttention(MultiHeadCausalSoftmaxAttention):
    """Windowed causal attention with ``n in {1, tau_t}`` instead of softmax.

    Args:
        norm: ``"one"`` for the unnormalized schedule ``n = 1``; ``"tau"`` for
            count normalization ``n = tau_t = min(t + 1, L)``.
    """

    def __init__(self, d_model: int, n_heads: int, L: int,
                 norm: str = "one") -> None:
        super().__init__(d_model, n_heads, L)
        if norm not in ("one", "tau"):
            raise ValueError(f"norm must be 'one' or 'tau', got {norm!r}")
        self.norm = norm

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        B, T, D = e.shape
        L, H, dh = self.L, self.n_heads, self.head_dim
        q = self.Wq(e).view(B, T, H, dh).transpose(1, 2)
        k = self.Wk(e).view(B, T, H, dh).transpose(1, 2)
        v = self.Wv(e).view(B, T, H, dh).transpose(1, 2)
        zeros = torch.zeros(B, H, L - 1, dh, device=e.device, dtype=e.dtype)
        k_win = torch.cat([zeros, k], dim=2).unfold(2, L, 1).permute(0, 1, 2, 4, 3)
        v_win = torch.cat([zeros, v], dim=2).unfold(2, L, 1).permute(0, 1, 2, 4, 3)
        scores = torch.einsum("bhtd,bhtjd->bhtj", q, k_win) / (dh ** 0.5)
        lag_idx = torch.arange(L - 1, -1, -1, device=e.device)
        scores = scores + self.p[:, lag_idx].view(1, H, 1, L)

        idx_i = torch.arange(T, device=e.device).view(T, 1)
        idx_j = torch.arange(L, device=e.device).view(1, L)
        valid = (idx_j >= (L - 1 - idx_i)).view(1, 1, T, L)

        # --- THE SWAP: linear weights, zeroed outside the window ---
        alpha = scores.masked_fill(~valid, 0.0)
        if self.norm == "tau":
            tau = valid.sum(dim=-1, keepdim=True).to(alpha.dtype)   # (1,1,T,1)
            alpha = alpha / tau

        out = torch.einsum("bhtj,bhtjd->bhtd", alpha, v_win)
        return self.Wo(out.transpose(1, 2).reshape(B, T, D))


class LlamaLinearBlock(nn.Module):
    """``LlamaBlock`` with the linear-attention module substituted in."""

    def __init__(self, d_model: int, n_heads: int, L: int, d_hidden: int,
                 norm: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadCausalLinearAttention(d_model, n_heads, L, norm)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_hidden)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        e = e + self.attn(self.norm1(e))
        return e + self.mlp(self.norm2(e))


class TransformerLinearBlockModel(nn.Module):
    """``TransformerBlockModel`` whose attention uses ``n in {1, tau_t}``.

    Identical stack to the softmax baseline -- same embedding, block count,
    output norm and readout -- so normalization is the single variable.
    """

    def __init__(self, d_model: int = 8, n_heads: int = 2, L: int = 116,
                 d_hidden: int = 18, n_layers: int = 2, d_in: int = 3,
                 d_out: int = 1, norm: str = "one") -> None:
        super().__init__()
        self.d_in, self.d_out, self.norm = d_in, d_out, norm
        self.emb = nn.Linear(d_in, d_model, bias=True)
        self.blocks = nn.ModuleList([
            LlamaLinearBlock(d_model, n_heads, L, d_hidden, norm)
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
