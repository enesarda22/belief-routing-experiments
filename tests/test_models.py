"""Small CPU checks of equations used by the experiments."""

import math
import unittest

import torch

from belief_routing.models.analytical import AttentionLayer, SSMLayer, SSMLayerSpec
from belief_routing.models.practical import Mamba2Block
from belief_routing.theory import (
    belief_spectrum,
    exponential_kernel,
    optimal_attention_window,
    optimal_ssm_decays,
    uniform_kernel,
)
from belief_routing.worlds import Case1World, cumulative_regret


def explicit_attention(layer: AttentionLayer, residual: torch.Tensor) -> torch.Tensor:
    query = layer._split_heads(layer.query(residual))
    key = layer._split_heads(layer.key(residual))
    value = layer._split_heads(layer.value(residual))
    attended = torch.zeros_like(value)
    for target in range(residual.shape[1]):
        first = max(0, target - layer.context_length + 1)
        for head in range(layer.num_heads):
            scores = torch.stack([
                (query[:, target, head] * key[:, source, head]).sum(-1)
                + (layer.position_bias[head, target - source]
                   if layer.position_bias is not None else 0.0)
                for source in range(first, target + 1)
            ], dim=1)
            if layer.layer_type == "softmax":
                scores = scores.softmax(dim=1)
            attended[:, target, head] = sum(
                scores[:, offset, None] * value[:, source, head]
                for offset, source in enumerate(range(first, target + 1))
            )
    joined = attended.flatten(2)
    return residual + layer.output(joined)


def explicit_ssm(layer: SSMLayer, residual: torch.Tensor) -> torch.Tensor:
    batch, time, residual_dim = residual.shape
    convolved = residual.new_zeros(batch, time, layer.num_heads, residual_dim)
    for target in range(time):
        for lag in range(min(layer.convolution.width, target + 1)):
            convolved[:, target] += (
                residual[:, target - lag, None]
                * layer.convolution.weight[:, :, lag]
            )

    def affine(weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bthe,hde->bthd", convolved, weight) + bias

    key = affine(layer.write_key_weight, layer.write_key_bias)
    value = affine(layer.write_value_weight, layer.write_value_bias)
    query = affine(layer.read_weight, layer.read_bias)
    gate = None
    if layer.transition_type == "diagonal_sigmoid":
        gate = torch.sigmoid(affine(layer.gate_weight, layer.gate_bias))

    state = residual.new_zeros(batch, layer.num_heads, layer.state_dim)
    updates = []
    for step in range(time):
        if layer.transition_type == "fixed":
            state = torch.einsum("hij,bhj->bhi", layer.transition_matrix, state)
        else:
            state = gate[:, step] * state
        state = state + key[:, step] * value[:, step]
        read = query[:, step] * state
        updates.append(torch.einsum("bhd,hed->be", read, layer.output_weight))
    return residual + torch.stack(updates, dim=1)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        torch.set_default_dtype(torch.float64)

    def tearDown(self) -> None:
        torch.set_default_dtype(torch.float32)

    def test_attention_matches_explicit_sum(self) -> None:
        residual = torch.randn(2, 6, 4)
        for kind in ("linear", "softmax"):
            for position_bias in (False, True):
                with self.subTest(kind=kind, position_bias=position_bias):
                    layer = AttentionLayer(4, 2, 2, 3, kind, position_bias)
                    torch.testing.assert_close(
                        layer(residual), explicit_attention(layer, residual)
                    )

    def test_ssm_matches_explicit_recurrence(self) -> None:
        residual = torch.randn(2, 5, 4)
        for transition in ("fixed", "diagonal_sigmoid"):
            with self.subTest(transition=transition):
                spec = SSMLayerSpec(convolution_width=3, transition=transition)
                layer = SSMLayer(4, 3, 2, spec)
                torch.testing.assert_close(layer(residual), explicit_ssm(layer, residual))

    def test_selective_scan_gradients_match_recurrence(self) -> None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                residual = torch.randn(2, 17, 4, device=device, requires_grad=True)
                layer = SSMLayer(4, 3, 2, SSMLayerSpec(3, "diagonal_sigmoid")).to(device)
                with torch.no_grad():
                    layer.gate_weight.normal_(std=0.2)
                    layer.convolution.weight.normal_(std=0.1)
                actual, expected = layer(residual), explicit_ssm(layer, residual)
                torch.testing.assert_close(actual, expected)
                probe = torch.randn_like(actual)
                inputs = (residual, *layer.parameters())
                actual_grad = torch.autograd.grad((actual * probe).sum(), inputs)
                expected_grad = torch.autograd.grad((expected * probe).sum(), inputs)
                for left, right in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(left, right)

    def test_case1_tokens_and_bayes_filter(self) -> None:
        identity = torch.eye(2)
        world = Case1World(identity, identity, noise_variance=1.0)
        batch = world.sample(
            3, 5, generator=torch.Generator().manual_seed(11), with_bayes=True
        )
        torch.testing.assert_close(batch.tokens[..., :2], batch.regressors[:, 1:])
        torch.testing.assert_close(batch.tokens[..., 2], batch.observations[:, :-1])
        torch.testing.assert_close(batch.tokens[..., 3:], batch.regressors[:, :-1])

        precision = torch.eye(2).expand(3, 2, 2).clone()
        natural = torch.zeros(3, 2)
        expected = []
        for time in range(5):
            x = batch.regressors[:, time]
            y = batch.observations[:, time]
            precision += x[:, :, None] * x[:, None, :]
            natural += x * y[:, None]
            posterior = torch.linalg.solve(precision, natural[:, :, None]).squeeze(-1)
            expected.append((batch.regressors[:, time + 1] * posterior).sum(-1))
        torch.testing.assert_close(batch.bayes, torch.stack(expected, dim=1))
        self.assertEqual(float(cumulative_regret(batch.bayes, batch.bayes)), 0.0)

    def test_stationary_theory_matches_closed_forms(self) -> None:
        one = torch.ones(1, 1)
        horizon = 100
        self.assertAlmostEqual(
            optimal_attention_window(horizon, one, one, 1.0), 30.0
        )
        width = 2.0 * math.sqrt(3.0 * horizon)
        self.assertAlmostEqual(
            float(optimal_ssm_decays(horizon, one, one, 1.0)[0]),
            (width - 1.0) / (width + 1.0),
        )

        sigma_theta = torch.tensor([[2.5, -1.5], [-1.5, 2.5]])
        _, _, belief, innovation = belief_spectrum(torch.eye(2), sigma_theta, 1.0)
        torch.testing.assert_close(belief, torch.tensor([1.0, 4.0]))
        torch.testing.assert_close(innovation, torch.tensor([7.0, 10.0]))
        self.assertAlmostEqual(
            optimal_attention_window(horizon, torch.eye(2), sigma_theta, 1.0),
            math.sqrt(3.0 * horizon * 17.0 / 5.0),
        )

        lags = torch.arange(4)
        box = uniform_kernel(lags, context_length=3, dimension=2)
        torch.testing.assert_close(box.diagonal(dim1=-2, dim2=-1)[:, 0],
                                   torch.tensor([1 / 3, 1 / 3, 1 / 3, 0.0]))
        decay = torch.tensor([0.5, 0.25])
        exponential = exponential_kernel(torch.arange(3), decay)
        torch.testing.assert_close(
            exponential.diagonal(dim1=-2, dim2=-1),
            torch.tensor([[0.5, 0.75], [0.25, 0.1875], [0.125, 0.046875]]),
        )

    def test_mamba_dense_and_chunked_scans_agree(self) -> None:
        dense = Mamba2Block(
            d_model=4, d_state=3, d_conv=2, expand=2, headdim=2,
            chunk_size=None,
        )
        chunked = Mamba2Block(
            d_model=4, d_state=3, d_conv=2, expand=2, headdim=2,
            chunk_size=3,
        )
        chunked.load_state_dict(dense.state_dict())
        inputs = torch.randn(2, 7, 4)
        torch.testing.assert_close(dense(inputs), chunked(inputs))


if __name__ == "__main__":
    unittest.main()
