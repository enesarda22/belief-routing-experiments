"""Small CPU checks for the kernel-only 501-observation Case-1 probe."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(os.environ.get("TPOMDP_RELEASE_ROOT", Path(__file__).resolve().parents[1]))
EXPERIMENT = ROOT / "experiments" / "analytical_case1"
DATA = Path(os.environ.get("TPOMDP_KERNEL_DATA_DIR", EXPERIMENT / "data"))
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
    def test_probe_config_and_training_protocol(self) -> None:
        self.assertEqual(runner.KERNEL["maximum_lag"], 500)
        self.assertEqual(runner.KERNEL["horizon"], 4096)
        self.assertEqual(runner.KERNEL["attention_ratio_label"], "1")
        self.assertEqual(runner.CONFIG["training"]["steps"], 5000)
        self.assertEqual(runner.CONFIG["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(runner.KERNEL["probe"], {
            "regression": "kernel_only",
            "episodes": 8192,
            "validation_episodes": 2048,
            "batch_size": 64,
            "ridge_fraction": 0.01,
            "bootstrap_replicates": 100,
            "seed": 20260904,
        })
        for obsolete in ("attention_kernel", "ssm_kernel", "mixed_derivative_kernel", "verify"):
            self.assertFalse(hasattr(runner, obsolete), obsolete)

    def test_bundled_data_and_summary_agree(self) -> None:
        summary = json.loads((DATA / "kernel_summary.json").read_text())
        probe = summary["behavioral_probe"]
        self.assertEqual(summary["horizon"], runner.KERNEL["horizon"])
        self.assertEqual(summary["lags"], [1, 500])
        self.assertEqual(probe["sequence_length"], 501)
        self.assertEqual(summary["selection"], "lowest validation cumulative regret")
        for key in ("regression", "episodes", "validation_episodes", "seed",
                    "ridge_fraction", "bootstrap_replicates"):
            self.assertEqual(probe[key], runner.KERNEL["probe"][key])
        self.assertEqual(probe["regression"], "kernel_only")
        with np.load(DATA / "kernel_data.npz") as data:
            self.assertEqual(set(data.files), {
                "lags", "attention_target", "ssm_target", "eigenvectors", "probe_lags",
                "attention_probe_kernel", "ssm_probe_kernel", "attention_probe_low",
                "attention_probe_high", "ssm_probe_low", "ssm_probe_high",
                "attention_probe_u0", "ssm_probe_u0", "probe_r_squared",
                "probe_validation_r_squared", "probe_ridge",
            })
            for key in ("lags", "probe_lags"):
                np.testing.assert_array_equal(data[key], np.arange(1, 501))
            for key in data.files:
                self.assertTrue(np.isfinite(data[key]).all(), key)
            for index, (family, seed) in enumerate((("attention", 1), ("ssm", 2))):
                record = summary[family]
                self.assertEqual(record["seed"], seed)
                self.assertEqual(probe[family]["checkpoint_seed"], seed)
                regrets = record["seed_regrets"]
                self.assertEqual(set(regrets), {str(value) for value in runner.CONFIG["seeds"]})
                self.assertEqual(int(min(regrets, key=regrets.get)), seed)
                self.assertAlmostEqual(record["cumulative_regret"], min(regrets.values()))
                self.assertNotIn("relative_kernel_error", record)
                self.assertNotIn("off_diagonal_fraction", record)
                expected_probe_keys = {
                    "checkpoint_seed", "r_squared", "validation_r_squared",
                    "relative_error_to_theory", "off_diagonal_energy_fraction",
                }
                if family == "attention":
                    expected_probe_keys.add("context_length")
                self.assertEqual(set(probe[family]), expected_probe_keys)
                for suffix in ("target", "probe_kernel", "probe_low", "probe_high"):
                    self.assertEqual(data[f"{family}_{suffix}"].shape, (500, 2, 2))
                self.assertEqual(data[f"{family}_probe_u0"].shape, (2, 2))
                self.assertTrue((data[f"{family}_probe_low"] <=
                                 data[f"{family}_probe_high"]).all())
                self.assertAlmostEqual(probe[family]["r_squared"],
                                       float(data["probe_r_squared"][index]))
                self.assertAlmostEqual(probe[family]["validation_r_squared"],
                                       float(data["probe_validation_r_squared"][index]))
                fitted = data[f"{family}_probe_kernel"]
                theory = data[f"{family}_target"]
                relative_error = np.linalg.norm(fitted - theory) / np.linalg.norm(theory)
                self.assertAlmostEqual(probe[family]["relative_error_to_theory"],
                                       float(relative_error))
                off_diagonal = fitted.copy()
                off_diagonal[:, 0, 0] = 0
                off_diagonal[:, 1, 1] = 0
                energy_fraction = np.square(off_diagonal).sum() / np.square(fitted).sum()
                self.assertAlmostEqual(probe[family]["off_diagonal_energy_fraction"],
                                       float(energy_fraction))
            self.assertEqual(summary["attention"]["context_length"], 204)
            self.assertEqual(probe["attention"]["context_length"], 204)
            self.assertAlmostEqual(probe["ridge_strength"], float(data["probe_ridge"]))

    def test_fresh_501_tokens_include_lag_zero_and_lag_500(self) -> None:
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

    def test_wild_bootstrap_is_seeded_and_keeps_the_kernel_only_fit(self) -> None:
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
