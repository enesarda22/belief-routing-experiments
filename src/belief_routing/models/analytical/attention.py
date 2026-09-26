"""Trainable base attention class used by the analytical experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _window_sum(values: torch.Tensor, length: int) -> torch.Tensor:
    """Sum the most recent ``length`` entries along the time dimension."""
    prefix = values.cumsum(dim=1)
    if length >= values.shape[1]:
        return prefix
    before_window = torch.cat(
        [torch.zeros_like(prefix[:, :length]), prefix[:, :-length]], dim=1
    )
    return prefix - before_window


def _position_weighted_sum(
    values: torch.Tensor, position_bias: torch.Tensor
) -> torch.Tensor:
    """Compute ``sum_lag position_bias[lag] * values[t - lag]`` per head."""
    batch, time, heads, width = values.shape
    length = position_bias.shape[1]
    channels = values.permute(0, 2, 3, 1).reshape(batch, heads * width, time)
    kernel = (
        position_bias[:, None, :]
        .expand(heads, width, length)
        .reshape(heads * width, 1, length)
        .flip(-1)
    )
    output = F.conv1d(
        channels, kernel, padding=length - 1, groups=heads * width
    )[:, :, :time]
    return output.reshape(batch, heads, width, time).permute(0, 3, 1, 2)


def _causal_windows(values: torch.Tensor, length: int) -> torch.Tensor:
    """Return zero-padded causal windows as ``(B, T, H, L, d)``."""
    padded = F.pad(values, (0, 0, 0, 0, length - 1, 0))
    return padded.unfold(1, length, 1).permute(0, 1, 2, 4, 3)


class AttentionLayer(nn.Module):
    """One residual layer from the paper's analytical attention class."""

    def __init__(
        self,
        residual_dim: int,
        head_dim: int,
        num_heads: int,
        context_length: int,
        layer_type: str,
        use_position_bias: bool = True,
    ) -> None:
        super().__init__()
        if layer_type not in {"linear", "softmax"}:
            raise ValueError("layer_type must be 'linear' or 'softmax'")
        if min(residual_dim, head_dim, num_heads, context_length) < 1:
            raise ValueError("all architecture dimensions must be positive")

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.context_length = context_length
        self.layer_type = layer_type

        joined_dim = num_heads * head_dim
        self.query = nn.Linear(residual_dim, joined_dim, bias=True)
        self.key = nn.Linear(residual_dim, joined_dim, bias=True)
        self.value = nn.Linear(residual_dim, joined_dim, bias=True)
        self.output = nn.Linear(joined_dim, residual_dim, bias=False)
        if use_position_bias:
            self.position_bias = nn.Parameter(torch.zeros(num_heads, context_length))
        else:
            self.register_parameter("position_bias", None)

    def _split_heads(self, values: torch.Tensor) -> torch.Tensor:
        return values.reshape(
            values.shape[0], values.shape[1], self.num_heads, self.head_dim
        )

    def _linear_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        key_value = key.unsqueeze(-1) * value.unsqueeze(-2)
        content = torch.einsum(
            "bthi,bthij->bthj",
            query,
            _window_sum(key_value, self.context_length),
        )
        if self.position_bias is None:
            return content
        return content + _position_weighted_sum(value, self.position_bias)

    def _softmax_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        key_window = _causal_windows(key, self.context_length)
        value_window = _causal_windows(value, self.context_length)
        scores = torch.einsum("bthi,bthli->bthl", query, key_window)
        if self.position_bias is not None:
            scores = scores + self.position_bias.flip(-1).view(
                1, 1, self.num_heads, self.context_length
            )

        time = query.shape[1]
        slots = torch.arange(self.context_length, device=query.device)
        valid = slots >= self.context_length - 1 - torch.arange(
            time, device=query.device
        )[:, None]
        scores = scores.masked_fill(~valid.view(1, time, 1, -1), -torch.inf)
        weights = scores.softmax(dim=-1)
        return torch.einsum("bthl,bthli->bthi", weights, value_window)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        query = self._split_heads(self.query(residual))
        key = self._split_heads(self.key(residual))
        value = self._split_heads(self.value(residual))
        if self.layer_type == "linear":
            attended = self._linear_attention(query, key, value)
        else:
            attended = self._softmax_attention(query, key, value)
        joined = attended.reshape(
            residual.shape[0], residual.shape[1], self.num_heads * self.head_dim
        )
        return residual + self.output(joined)


class Attention(nn.Module):
    """Analytically tractable attention model from the paper.

    ``layer_types`` determines both depth and the attention rule in each layer.
    Useful settings are ``("linear",)`` for Case 1,
    ``("linear", "linear")`` for Case 2.a, and
    ``("softmax", "linear")`` for Case 2.b.
    """

    def __init__(
        self,
        input_dim: int,
        residual_dim: int,
        head_dim: int,
        num_heads: int,
        context_length: int,
        layer_types: Sequence[str] = ("linear",),
        output_dim: int = 1,
        use_position_bias: bool = True,
    ) -> None:
        super().__init__()
        if not layer_types:
            raise ValueError("layer_types must contain at least one layer")
        if input_dim < 1 or output_dim < 1:
            raise ValueError("input_dim and output_dim must be positive")
        self.embedding = nn.Linear(input_dim, residual_dim, bias=True)
        self.layers = nn.ModuleList(
            AttentionLayer(
                residual_dim,
                head_dim,
                num_heads,
                context_length,
                layer_type,
                use_position_bias,
            )
            for layer_type in layer_types
        )
        self.readout = nn.Linear(residual_dim, output_dim, bias=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.embedding(tokens)
        for layer in self.layers:
            residual = layer(residual)
        output = self.readout(residual)
        return output.squeeze(-1) if output.shape[-1] == 1 else output
