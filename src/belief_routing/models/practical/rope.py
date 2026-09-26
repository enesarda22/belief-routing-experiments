"""Local attention with rotary query/key positions."""

import math
from numbers import Integral

import torch
from torch import nn


def _resolve_rotary_dim(head_dim, rotary_dim):
    if rotary_dim is None:
        return 2 * (head_dim // 2)
    if (isinstance(rotary_dim, bool) or not isinstance(rotary_dim, Integral)
            or rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2):
        raise ValueError("rotary_dim must be an even integer between 0 and head_dim")
    return int(rotary_dim)


def _resolve_position_scale(position_scale):
    if not math.isfinite(position_scale) or position_scale <= 0:
        raise ValueError("RoPE position_scale must be positive and finite")
    return float(position_scale)


def apply_rotary_qk(q, k, theta=10000.0, position_offset=0, *, rotary_dim=None,
                    position_scale=1.0):
    """Rotate adjacent pairs of (batch, heads, time, head_dim) Q and K.

    Only the first ``rotary_dim`` coordinates rotate; zero is exact identity.
    By default all adjacent pairs rotate, leaving an odd last coordinate alone.
    Frequencies use the full head dimension, including the unrotated tail.
    ``position_scale`` divides positions, including any offset, before rotation.
    """
    position_scale = _resolve_position_scale(position_scale)
    dim = q.shape[-1]
    rotated_dim = _resolve_rotary_dim(dim, rotary_dim)
    if rotated_dim == 0:
        return q, k
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    exponent = torch.arange(0, rotated_dim, 2, device=q.device, dtype=dtype) / dim
    positions = torch.arange(q.shape[-2], device=q.device, dtype=dtype)
    positions = positions + position_offset
    if position_scale != 1.0:
        positions = positions / position_scale
    angles = torch.outer(positions, theta ** (-exponent))
    cosine, sine = angles.cos(), angles.sin()

    def rotate(x):
        pairs = x[..., :rotated_dim].to(dtype).reshape(*x.shape[:-1], rotated_dim // 2, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2).to(x.dtype)
        return torch.cat((rotated, x[..., rotated_dim:]), dim=-1)

    return rotate(q), rotate(k)


class RoPEAttention(nn.Module):
    """Causal windowed attention with rotary query/key positions."""

    def __init__(self, d_model, n_heads, L, theta=10000.0, *, linear=False,
                 rotary_dim=None, position_scale=1.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.linear = linear
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("RoPE theta must be positive and finite")
        self.d_model, self.n_heads = d_model, n_heads
        self.head_dim, self.L, self.theta = d_model // n_heads, L, float(theta)
        self.rotary_dim = _resolve_rotary_dim(self.head_dim, rotary_dim)
        self.position_scale = _resolve_position_scale(position_scale)
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, e):
        batch, length, dim = e.shape
        heads, head_dim, window = self.n_heads, self.head_dim, self.L
        q = self.Wq(e).view(batch, length, heads, head_dim).transpose(1, 2)
        k = self.Wk(e).view(batch, length, heads, head_dim).transpose(1, 2)
        v = self.Wv(e).view(batch, length, heads, head_dim).transpose(1, 2)
        q, k = apply_rotary_qk(q, k, self.theta, rotary_dim=self.rotary_dim,
                               position_scale=self.position_scale)

        zeros = e.new_zeros(batch, heads, window - 1, head_dim)
        k_window = torch.cat((zeros, k), dim=2).unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        v_window = torch.cat((zeros, v), dim=2).unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        scores = torch.einsum("bhtd,bhtjd->bhtj", q, k_window) / head_dim**0.5
        time = torch.arange(length, device=e.device).view(length, 1)
        slot = torch.arange(window, device=e.device).view(1, window)
        valid = (slot >= window - 1 - time).view(1, 1, length, window)
        if self.linear:
            weights = scores.masked_fill(~valid, 0.0)
        else:
            weights = scores.masked_fill(~valid, float("-inf")).softmax(dim=-1)
        out = torch.einsum("bhtj,bhtjd->bhtd", weights, v_window)
        return self.Wo(out.transpose(1, 2).reshape(batch, length, dim))
