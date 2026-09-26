"""Small CPU checks for the kernel-only 501-observation Case-1 probe."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "analytical_case1"
SPEC = importlib.util.spec_from_file_location(
    "case1_kernel_runner_tests", EXPERIMENT / "run_kernels.py"
)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class TokenReadout(torch.nn.Module):
    """Cheap deterministic predictions; record the actual observation horizon."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.horizons = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.horizons.append(tokens.shape[1])
        return self.scale * tokens[..., 2]


class Case1KernelTests(unittest.TestCase):
    def test_501_tokens_include_lag_zero_and_lag_500(self) -> None:
        attention, ssm = TokenReadout(1.0), TokenReadout(2.0)
        device = torch.device("cpu")
        seed, episodes = 73, 2
        features, targets = runner.collect_probe_bank(
            attention, ssm, torch.eye(2), episodes, episodes, 500, seed, device
        )
        self.assertEqual(attention.horizons, [501])
        self.assertEqual(ssm.horizons, [501])
        self.assertEqual(features.shape, (episodes, 2004))
        batch = runner.make_world(device).sample(
            episodes, 501, generator=runner.paired_generator(device, seed)
        )
        query = batch.regressors[:, -1]
        expected = torch.einsum(
            "bi,buj,bu->buij", query,
            batch.regressors[:, :-1].flip(1), batch.observations[:, :-1].flip(1)
        ).double()
        torch.testing.assert_close(features.reshape(episodes, 501, 2, 2), expected)
        for lag, source in ((0, 500), (500, 0)):
            endpoint = (query[:, :, None] * batch.regressors[:, source, None, :]
                        * batch.observations[:, source, None, None]).double()
            torch.testing.assert_close(features[:, 4 * lag:4 * (lag + 1)],
                                       endpoint.flatten(1))
        final_y = batch.observations[:, 500].double()
        torch.testing.assert_close(targets, torch.stack((final_y, 2 * final_y), dim=1))

    @staticmethod
    def synthetic_bank():
        """Nonzero means make accidental centering/intercept fitting detectable."""
        generator = torch.Generator().manual_seed(491)
        features = torch.randn(24, 4, generator=generator, dtype=torch.float64)
        features += torch.tensor([2.0, -1.0, 3.0, 0.5], dtype=torch.float64)
        weights = torch.tensor(
            [[0.2, -0.7], [0.4, 0.1], [-0.3, 0.5], [0.8, -0.2]],
            dtype=torch.float64,
        )
        targets = features @ weights + torch.tensor([4.0, -2.0], dtype=torch.float64)
        targets += 0.1 * torch.randn(24, 2, generator=generator, dtype=torch.float64)
        return features, targets

    def test_kernel_only_fit_matches_uncentered_rms_scaled_ridge(self) -> None:
        features, targets = self.synthetic_bank()
        fraction = 0.2
        fitted = runner.fit_probe(features, targets, fraction, 21, 83)
        self.assertEqual(set(fitted), {"coefficients", "low", "high", "r_squared", "ridge"})
        self.assertEqual(fitted["coefficients"].shape, (4, 2))
        scale = features.square().mean(dim=0).sqrt()
        standardized = features / scale
        gram = standardized.T @ standardized
        ridge = fraction * float(gram.trace()) / features.shape[1]
        expected = torch.linalg.solve(
            gram + ridge * torch.eye(features.shape[1], dtype=torch.float64),
            standardized.T @ targets,
        ) / scale[:, None]
        torch.testing.assert_close(fitted["coefficients"], expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(fitted["ridge"], ridge)
        self.assertAlmostEqual(ridge, fraction * features.shape[0])

        # Centering would implicitly permit an intercept and produce a different fit.
        centered = features - features.mean(dim=0)
        centered_scale = centered.square().mean(dim=0).sqrt()
        centered_standardized = centered / centered_scale
        centered_gram = centered_standardized.T @ centered_standardized
        centered_coefficients = torch.linalg.solve(
            centered_gram + ridge * torch.eye(features.shape[1], dtype=torch.float64),
            centered_standardized.T @ (targets - targets.mean(dim=0)),
        ) / centered_scale[:, None]
        self.assertGreater(float((expected - centered_coefficients).norm()), 0.1)

        predictions = features @ expected
        centered_total = (targets - targets.mean(dim=0)).square().sum(dim=0)
        expected_r_squared = 1 - (targets - predictions).square().sum(dim=0) / centered_total
        torch.testing.assert_close(fitted["r_squared"], expected_r_squared)
        for key in ("low", "high"):
            self.assertEqual(fitted[key].shape, (4, 2))
            self.assertTrue(torch.isfinite(fitted[key]).all())
        self.assertTrue((fitted["low"] <= fitted["high"]).all())

    def test_held_out_r_squared_uses_kernel_only_prediction_and_centered_total(self) -> None:
        features, targets = self.synthetic_bank()
        coefficients = torch.zeros(4, 2, dtype=torch.float64)
        actual = runner.probe_r_squared(features, targets, coefficients)
        residual_sum = targets.square().sum(dim=0)
        centered_total = (targets - targets.mean(dim=0)).square().sum(dim=0)
        expected = 1 - residual_sum / centered_total
        torch.testing.assert_close(actual, expected)
        # A zero prediction has uncentered R^2 = 0; conventional centered R^2
        # is negative here because the target means are intentionally nonzero.
        self.assertTrue((actual < -0.01).all())

    def test_rademacher_perturbation_is_seeded_and_keeps_the_kernel_only_fit(self) -> None:
        features, targets = self.synthetic_bank()
        first = runner.fit_probe(features, targets, 0.01, 21, 83)
        repeat = runner.fit_probe(features, targets, 0.01, 21, 83)
        other = runner.fit_probe(features, targets, 0.01, 21, 84)
        for key in ("coefficients", "low", "high", "r_squared"):
            torch.testing.assert_close(first[key], repeat[key], atol=0, rtol=0)
        torch.testing.assert_close(first["coefficients"], other["coefficients"], atol=0, rtol=0)
        torch.testing.assert_close(first["r_squared"], other["r_squared"], atol=0, rtol=0)
        self.assertFalse(torch.equal(first["low"], other["low"]))


if __name__ == "__main__":
    unittest.main()
