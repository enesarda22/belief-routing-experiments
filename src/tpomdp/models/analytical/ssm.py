"""Trainable base state-space class used by the analytical experiments.

It contains the fixed and coordinatewise-sigmoid transition paths used by the
Case 1, 2.a, and 2.b experiments. The paper's other transition ablations and
count-calibrated appendix extensions are intentionally outside this minimal
experimental API.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SSMLayerSpec:
    """The two architectural choices that may vary between SSM layers."""

    convolution_width: int = 1
    transition: str = "fixed"
    initial_decay: float = 0.9

    def __post_init__(self) -> None:
        if self.convolution_width < 1:
            raise ValueError("convolution_width must be positive")
        if self.transition not in {"fixed", "diagonal_sigmoid"}:
            raise ValueError(
                "transition must be 'fixed' or 'diagonal_sigmoid'"
            )
        if not 0.0 < self.initial_decay < 1.0:
            raise ValueError("initial_decay must lie between zero and one")


class CoordinatewiseConvolution(nn.Module):
    """Per-head causal convolution using coordinatewise multiplication."""

    def __init__(self, residual_dim: int, num_heads: int, width: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.width = width
        self.weight = nn.Parameter(torch.zeros(num_heads, residual_dim, width))
        with torch.no_grad():
            self.weight[:, :, 0] = 1.0

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        batch, time, residual_dim = residual.shape
        channels = (
            residual.transpose(1, 2)
            .unsqueeze(1)
            .expand(batch, self.num_heads, residual_dim, time)
            .reshape(batch, self.num_heads * residual_dim, time)
        )
        kernel = self.weight.reshape(
            self.num_heads * residual_dim, 1, self.width
        ).flip(-1)
        output = F.conv1d(
            channels,
            kernel,
            padding=self.width - 1,
            groups=self.num_heads * residual_dim,
        )[:, :, :time]
        return output.reshape(
            batch, self.num_heads, residual_dim, time
        ).permute(0, 3, 1, 2)


def _head_affine(
    inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return torch.einsum("bthe,hde->bthd", inputs, weight) + bias


def _fixed_scan(write: torch.Tensor, transition: torch.Tensor) -> torch.Tensor:
    """Evaluate ``h_t = transition @ h_{t-1} + write_t`` in parallel."""
    time = write.shape[1]
    state = write
    products = transition.unsqueeze(0).expand(time, -1, -1, -1)
    offset = 1
    while offset < time:
        tail_state = state[:, offset:] + torch.einsum(
            "thij,bthj->bthi", products[offset:], state[:, :-offset]
        )
        tail_products = torch.einsum(
            "thij,thjk->thik", products[offset:], products[:-offset]
        )
        state = torch.cat((state[:, :offset], tail_state), dim=1)
        products = torch.cat((products[:offset], tail_products), dim=0)
        offset *= 2
    return state


def _diagonal_scan(write: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Evaluate ``h_t = gate_t * h_(t-1) + write_t`` by prefix composition."""
    state, products = write, gate
    offset = 1
    while offset < write.shape[1]:
        tail_state = state[:, offset:] + products[:, offset:] * state[:, :-offset]
        tail_products = products[:, offset:] * products[:, :-offset]
        state = torch.cat((state[:, :offset], tail_state), dim=1)
        products = torch.cat((products[:, :offset], tail_products), dim=1)
        offset *= 2
    return state


class SSMLayer(nn.Module):
    """One residual layer from the paper's analytical SSM class."""

    def __init__(
        self,
        residual_dim: int,
        state_dim: int,
        num_heads: int,
        spec: SSMLayerSpec,
    ) -> None:
        super().__init__()
        if min(residual_dim, state_dim, num_heads) < 1:
            raise ValueError("all architecture dimensions must be positive")
        self.state_dim = state_dim
        self.num_heads = num_heads
        self.transition_type = spec.transition
        self.convolution = CoordinatewiseConvolution(
            residual_dim, num_heads, spec.convolution_width
        )

        shape = (num_heads, state_dim, residual_dim)
        self.write_key_weight = nn.Parameter(torch.empty(shape))
        self.write_key_bias = nn.Parameter(torch.zeros(num_heads, state_dim))
        self.write_value_weight = nn.Parameter(torch.empty(shape))
        self.write_value_bias = nn.Parameter(torch.zeros(num_heads, state_dim))
        self.read_weight = nn.Parameter(torch.empty(shape))
        self.read_bias = nn.Parameter(torch.zeros(num_heads, state_dim))
        self.output_weight = nn.Parameter(
            torch.empty(num_heads, residual_dim, state_dim)
        )

        if spec.transition == "fixed":
            identity = torch.eye(state_dim).expand(num_heads, -1, -1).clone()
            self.transition_matrix = nn.Parameter(spec.initial_decay * identity)
            self.register_parameter("gate_weight", None)
            self.register_parameter("gate_bias", None)
        else:
            self.register_parameter("transition_matrix", None)
            self.gate_weight = nn.Parameter(torch.zeros(shape))
            initial_logit = math.log(spec.initial_decay / (1.0 - spec.initial_decay))
            self.gate_bias = nn.Parameter(
                torch.full((num_heads, state_dim), initial_logit)
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in (
            self.write_key_weight,
            self.write_value_weight,
            self.read_weight,
        ):
            nn.init.xavier_uniform_(weight.flatten(0, 1))
        nn.init.xavier_uniform_(self.output_weight.flatten(0, 1))

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        convolved = self.convolution(residual)
        write_key = _head_affine(
            convolved, self.write_key_weight, self.write_key_bias
        )
        write_value = _head_affine(
            convolved, self.write_value_weight, self.write_value_bias
        )
        write = write_key * write_value
        query = _head_affine(convolved, self.read_weight, self.read_bias)
        gate = None
        if self.transition_type == "diagonal_sigmoid":
            gate = torch.sigmoid(
                _head_affine(convolved, self.gate_weight, self.gate_bias)
            )

        if self.transition_type == "fixed":
            states = _fixed_scan(write, self.transition_matrix)
        else:
            states = _diagonal_scan(write, gate)
        read = query * states
        return residual + torch.einsum("bthd,hed->bte", read, self.output_weight)


class SSM(nn.Module):
    """Analytically tractable SSM model from the paper.

    Case 1 uses one fixed layer with convolution width one. Case 2.a changes
    that width to ``K + 1``. Case 2.b uses a diagonal-sigmoid first layer and
    a fixed second layer with convolution widths one and two.
    """

    def __init__(
        self,
        input_dim: int,
        residual_dim: int,
        state_dim: int,
        num_heads: int,
        layers: Sequence[SSMLayerSpec] = (SSMLayerSpec(),),
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        if not layers:
            raise ValueError("layers must contain at least one layer")
        if min(input_dim, residual_dim, state_dim, num_heads, output_dim) < 1:
            raise ValueError("all architecture dimensions must be positive")
        if any(layer.transition != "fixed" for layer in layers[1:]):
            raise ValueError("only the first SSM layer may use a selective transition")
        self.embedding = nn.Linear(input_dim, residual_dim, bias=True)
        self.layers = nn.ModuleList(
            SSMLayer(residual_dim, state_dim, num_heads, spec) for spec in layers
        )
        self.readout = nn.Linear(residual_dim, output_dim, bias=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.embedding(tokens)
        for layer in self.layers:
            residual = layer(residual)
        output = self.readout(residual)
        return output.squeeze(-1) if output.shape[-1] == 1 else output
