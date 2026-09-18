"""CPU checks for scalar-zero kernel alignment; no outcome is asserted."""
from __future__ import annotations

import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "kernel_alignment_runner", ROOT / "experiments" / "kernel_alignment" / "run.py"
)
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run
spec.loader.exec_module(run)
torch.set_num_threads(2)


class ScalarKernelProtocol(unittest.TestCase):
    def test_sixty_fixed_cells(self):
        self.assertEqual(len(run.experiment_grid()), 60)
        self.assertEqual(run.SEEDS, tuple(range(5900, 5910)))
        self.assertEqual(run.STEPS, 600)

    def test_published_profile_and_frozen_reference_labels(self):
        self.assertEqual(run.PUBLICATION_PROFILE, "large")
        profiles = run.CONFIG["probe"]["profiles"]
        self.assertEqual(set(profiles), {"large", "small"})
        self.assertEqual((profiles["large"]["episodes"], profiles["large"]["validation_episodes"]), (131072, 8192))
        self.assertEqual((profiles["small"]["episodes"], profiles["small"]["validation_episodes"]), (8192, 2048))
        self.assertEqual(profiles["large"]["frozen_reference_profile"], "large")
        self.assertEqual(profiles["small"]["frozen_reference_profile"], "primary")
        self.assertEqual(run.consolidate.__defaults__, ("large",))

    def test_bundled_profile_identity(self):
        directory = ROOT / "experiments/kernel_alignment/data"
        for name, profile in (("plot_data.npz", "large"), ("plot_data_small.npz", "small")):
            with np.load(directory / name) as data:
                self.assertEqual(str(data["probe_profile"].item()), profile)
                self.assertEqual(int(data["fit_episodes"]), run.CONFIG["probe"]["profiles"][profile]["episodes"])
                np.testing.assert_array_equal(data["paired_seeds"], np.arange(5900, 5910))
                for condition in run.CONDITIONS:
                    self.assertEqual(data[condition.name].shape, (10, 128))
                    self.assertTrue(np.isfinite(data[condition.name]).all())

    def test_scalar_tokens_and_oracles(self):
        self.assertTrue(run.verify_oracles()["verified"])
        for task in ("uniform", "exponential"):
            bank = run.generate(task, 9, 123)
            self.assertEqual(bank["tokens"].shape, (9, 129, 1))
            np.testing.assert_array_equal(bank["tokens"][:, 0], 0)
            np.testing.assert_array_equal(bank["tokens"][:, 1:, 0], bank["observations"].astype(np.float32))
            np.testing.assert_allclose(bank["observations"] @ run.bayes_weights(task).T, bank["posterior"], atol=2e-14)

    def test_folded_initialization_all_conditions(self):
        for condition in run.CONDITIONS:
            original = run.build_model(condition.architecture, 5900)
            run.apply_initialization(original, condition)
            expected_rng = torch.random.get_rng_state().clone()
            scalar = run.build_scalar_model(condition, 5900)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
            name = "emb" if condition.architecture == "transformer" else "input_proj"
            before, after = getattr(original, name), getattr(scalar, name)
            self.assertEqual(after.in_features, 1)
            self.assertEqual(scalar.d_in, 1)
            torch.testing.assert_close(after.weight, before.weight[:, :1], rtol=0, atol=0)
            torch.testing.assert_close(after.bias, before.bias + before.weight[:, 1], rtol=0, atol=0)
            values = torch.tensor([[-3.], [0.], [.37], [3.]])
            triples = torch.cat([values, torch.ones_like(values), torch.zeros_like(values)], 1)
            torch.testing.assert_close(after(values), before(triples), rtol=0, atol=2e-6)
            for key, value in original.state_dict().items():
                if key not in (name + ".weight", name + ".bias"):
                    torch.testing.assert_close(scalar.state_dict()[key], value, rtol=0, atol=0)
            self.assertTrue(all(p.requires_grad for p in scalar.parameters()))

    def test_scalar_forward_loss_and_checkpoint_roundtrip(self):
        for condition in (run.CONDITIONS[0], run.CONDITIONS[1]):
            model = run.build_scalar_model(condition, 5900)
            bank = run.generate(condition.task, 2, 34)
            tokens = torch.from_numpy(bank["tokens"])
            output = model(tokens)
            self.assertEqual(output.shape, (2, 129))
            target = torch.from_numpy(bank["posterior"]).float()
            optimizer = torch.optim.AdamW(model.parameters(), lr=run.LR)
            loss = ((output[:, 1:] - target)**2).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            torch.nn.utils.clip_grad_norm_(model.parameters(), run.GRAD_CLIP)
            optimizer.step()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.pt"
                torch.save(model.state_dict(), path)
                restored = run.build_scalar_model(condition, 5900)
                restored.load_state_dict(torch.load(path, weights_only=True))
                torch.testing.assert_close(model(tokens), restored(tokens), rtol=0, atol=0)

    def test_nested_banks(self):
        original = run.CONFIG["probe"]["block_episodes"]
        try:
            run.CONFIG["probe"]["block_episodes"] = 8
            for task in ("uniform", "exponential"):
                small = run.probe_bank(task, 5900, "validation", 3)
                large = run.probe_bank(task, 5900, "validation", 16)
                for key in small:
                    np.testing.assert_array_equal(small[key], large[key][:3])
                independent = run.probe_bank(task, 5900, "fit", 3)
                self.assertFalse(np.array_equal(small["observations"], independent["observations"]))
        finally:
            run.CONFIG["probe"]["block_episodes"] = original

    def test_ridge_and_r2_match_direct_formula(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(128, 7)) * np.arange(1, 8) + .5
        xv = rng.normal(size=(25, 7)) * np.arange(1, 8) + .8
        coef = rng.normal(size=7)
        y, yv = x @ coef + .7, xv @ coef + .7
        result = run.fit_kernel(x, y, xv, yv, ridge_fraction=.01, bootstrap_replicates=20, bootstrap_seed=99)
        scale = np.sqrt(np.mean(x*x, axis=0))
        expected = np.linalg.solve(x.T @ x + .01*len(x)*np.diag(scale**2), x.T @ y)
        np.testing.assert_allclose(result["kernel"], expected, atol=2e-14)
        expected_r2 = 1 - np.sum((yv - xv @ expected)**2) / np.sum((yv - yv.mean())**2)
        self.assertAlmostEqual(float(result["validation_r2"]), expected_r2, places=14)
        self.assertEqual(result["kernel"].shape, (7,))
        self.assertGreater(abs(float(result["residual_mean"])), .1)

    def test_bootstrap_reproducible(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(64, 5))
        y = np.sin(x[:, 0])
        kwargs = dict(ridge_fraction=.01, bootstrap_replicates=20, bootstrap_seed=5)
        a = run.fit_kernel(x, y, x, y, **kwargs)
        b = run.fit_kernel(x, y, x, y, **kwargs)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["kernel_bootstrap"].shape, (20, 5))

    def test_zero_ridge_recovers_linear_kernel(self):
        bank = run.generate("exponential", 512, 12)
        validation = run.generate("exponential", 128, 13)
        fit = run.fit_kernel(bank["observations"][:, ::-1], bank["posterior"][:, -1],
                             validation["observations"][:, ::-1], validation["posterior"][:, -1],
                             ridge_fraction=0., bootstrap_replicates=10, bootstrap_seed=1)
        np.testing.assert_allclose(fit["kernel"], run.bayes_weights("exponential")[-1, ::-1], atol=2e-14)
        self.assertAlmostEqual(float(fit["validation_r2"]), 1.0, places=14)

    def test_normalized_regret_definition(self):
        prediction = np.array([[1., 2.], [3., 4.]])
        target = np.array([[0., 2.], [4., 3.]])
        self.assertEqual(run.normalized_mse(prediction, target), 3. / 29.)

    def test_consolidate_reports_ratios_of_mean_prediction_errors(self):
        # Uniform ratio of means is 6/2=3, not mean([6/1, 6/3])=4.
        errors = {
            "uniform_transformer": [1., 3.] * 5,
            "uniform_mamba2": [6.] * 10,
            "uniform_counter_aligned": [1.5] * 10,
            "exponential_transformer": [8.] * 10,
            "exponential_mamba2": [1.] * 10,
            "exponential_counter_aligned": [2.] * 10,
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for condition in run.CONDITIONS:
                for index, seed in enumerate(run.SEEDS):
                    np.savez(run.output_path(directory, condition, seed),
                             normalized_mse=errors[condition.name][index])
                    probe = run.probe_path(directory, condition, seed, "large")
                    probe.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(probe, steps=run.STEPS, condition=condition.name,
                             seed=seed, protocol=run.PROTOCOL, profile="large",
                             kernel=np.full(128, index), bayes_kernel=np.ones(128),
                             validation_r2=.5, standard_error=np.full(128, .1),
                             oracle_fitted_kernel=np.full(128, .9))
            output = io.StringIO()
            destination = directory / "plot_data.npz"
            with redirect_stdout(output):
                run.consolidate(directory, destination)
            report = output.getvalue()
            self.assertIn("arithmetic mean over 10 seeds", report)
            self.assertIn("uniform_transformer: 2", report)
            self.assertIn("uniform: mamba2/transformer = 3x (3.0x rounded)", report)
            self.assertIn("exponential: transformer/mamba2 = 8x (8.0x rounded)", report)
            self.assertIn("counter-aligned mamba2 reduces mean Q by 75.0%", report)
            self.assertIn("counter-aligned transformer reduces mean Q by 75.0%", report)
            self.assertIn("held-out R2=0.50000; all-lag relative kernel error=370.00%", report)
            self.assertIn("displayed MAE=3.7; lag-zero MAE=3.7", report)
            self.assertIn("stochastic floor=0.0797885; oracle relative error=10.000%", report)
            with np.load(destination) as data:
                for condition in run.CONDITIONS:
                    np.testing.assert_array_equal(
                        data[condition.name], np.repeat(np.arange(10)[:, None], 128, axis=1))

    def test_prediction_intervals_keep_seeds_paired(self):
        factors = dict(uniform_transformer=1., uniform_mamba2=3.,
                       uniform_counter_aligned=.75, exponential_transformer=8.,
                       exponential_mamba2=1., exponential_counter_aligned=2.)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for condition in run.CONDITIONS:
                for index, seed in enumerate(run.SEEDS):
                    np.savez(run.output_path(directory, condition, seed),
                             normalized_mse=factors[condition.name] * (index + 1))
            output = io.StringIO()
            with redirect_stdout(output):
                run.print_prediction_summary(directory)
            report = output.getvalue()
            # Each paired ratio is constant despite variation between seeds.
            self.assertIn("95% CI [3.00, 3.00]", report)
            self.assertIn("95% CI [8.00, 8.00]", report)
            self.assertEqual(report.count("95% CI [0.250, 0.250]"), 2)
            self.assertIn("mismatch ratio = 2.67; 95% CI [2.67, 2.67]", report)
            self.assertEqual(report.count("lower Q in 10/10 paired seeds"), 4)


if __name__ == "__main__":
    unittest.main()
