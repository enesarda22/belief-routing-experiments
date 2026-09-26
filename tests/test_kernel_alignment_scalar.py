"""CPU checks for scalar kernel alignment; no learning outcome is asserted."""
from __future__ import annotations

import importlib.util
import io
import json
import math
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
plot_spec = importlib.util.spec_from_file_location(
    "kernel_alignment_plot", ROOT / "experiments" / "kernel_alignment" / "plot.py"
)
plot = importlib.util.module_from_spec(plot_spec)
sys.modules[plot_spec.name] = plot
plot_spec.loader.exec_module(plot)
torch.set_num_threads(2)


@torch.no_grad()
def planted_ramp_slope(model, task, seed, lags=41):
    from belief_routing.models.practical.rope import apply_rotary_qk
    tokens = torch.from_numpy(run.generate(task, 1024, run.rng_seed("counter-aligned-check", task, seed))["tokens"])
    attn = model.blocks[0].attn
    x = model.blocks[0].norm1(model.emb(tokens))
    q = attn.Wq(x).view(len(tokens), -1, attn.n_heads, attn.head_dim).transpose(1, 2).double()
    k = attn.Wk(x).view(len(tokens), -1, attn.n_heads, attn.head_dim).transpose(1, 2).double()
    q, k = apply_rotary_qk(q, k, attn.theta, rotary_dim=attn.rotary_dim, position_scale=attn.position_scale)
    logits = torch.einsum("nhd,nhsd->nhs", q[:, :, -1], k) / math.sqrt(attn.head_dim)
    profile = logits.mean(dim=(0, 1)).flip(-1)[:lags].numpy()
    return float(np.polyfit(np.arange(lags), profile, 1)[0])


class ScalarKernelProtocol(unittest.TestCase):
    def assert_state_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0,
                                       msg=lambda message: f"{name}: {message}")

    def test_train_cell_uses_configured_adamw_and_warmup_cosine_schedule(self):
        # Run the real training loop briefly on CPU and record what the optimizer actually used.
        steps, records = 20, []
        original_adamw = torch.optim.AdamW

        class RecordingAdamW(original_adamw):
            def step(self, *args, **kwargs):
                group = self.param_groups[0]
                records.append((group["lr"], tuple(group["betas"]), group["weight_decay"]))
                return super().step(*args, **kwargs)

        saved = {name: getattr(run, name) for name in ("FINAL_EPISODES", "EVAL_BATCH", "BATCH")}
        try:
            torch.optim.AdamW = RecordingAdamW
            run.FINAL_EPISODES, run.EVAL_BATCH, run.BATCH = 16, 8, 2
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                condition = run.Condition("uniform_mamba2", "uniform", "mamba2")
                run.train_cell(condition, 7000, torch.device("cpu"), Path(directory), steps, False)
        finally:
            torch.optim.AdamW = original_adamw
            for name, value in saved.items():
                setattr(run, name, value)
        self.assertEqual(len(records), steps)
        warmup = max(1, round(run.OPTIMIZER["warmup_fraction"] * steps))
        expected = [run.LR * ((n + 1) / warmup if n < warmup
                              else .5 * (1 + math.cos(math.pi * (n - warmup) / max(1, steps - warmup))))
                    for n in range(steps)]
        for n, (lr, betas, weight_decay) in enumerate(records):
            self.assertAlmostEqual(lr, expected[n], places=12, msg=f"learning rate at update {n + 1}")
            self.assertEqual(betas, tuple(run.OPTIMIZER["betas"]))
            self.assertEqual(weight_decay, run.OPTIMIZER["weight_decay"])
        self.assertAlmostEqual(max(r[0] for r in records), run.LR, places=12)
        self.assertLess(records[-1][0], .02 * run.LR)


    def test_scalar_tokens_and_oracles(self):
        for task in ("uniform", "exponential"):
            bank = run.generate(task, 9, 123)
            self.assertEqual(bank["tokens"].shape, (9, 129, 1))
            np.testing.assert_array_equal(bank["tokens"][:, 0], 0)
            np.testing.assert_array_equal(bank["tokens"][:, 1:, 0], bank["observations"].astype(np.float32))
            np.testing.assert_allclose(bank["observations"] @ run.bayes_weights(task).T,
                                       bank["posterior"], atol=2e-14)

    def test_scalar_constructor_and_rng(self):
        for architecture, label, constructor in (
            ("transformer", "attention", run.TransformerBlockModel),
            ("mamba2", "mamba", run.Mamba2RegressionModel),
        ):
            for seed in run.SEEDS:
                torch.manual_seed(run.rng_seed("model", label, seed))
                options = dict(run.CONFIG["models"][architecture])
                if architecture == "transformer":
                    options.update(rope_theta=10000., rope_position_scale=1.)
                if architecture == "mamba2":
                    self.assertEqual(options.pop("d_inner"), 64)
                    options["expand"] = 2
                expected_model = constructor(**options)
                expected_rng = torch.random.get_rng_state().clone()
                actual = run.build_model(architecture, seed)
                self.assert_state_equal(actual.state_dict(), expected_model.state_dict())
                self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
                projection = actual.emb if architecture == "transformer" else actual.input_proj
                self.assertEqual((actual.d_in, projection.in_features), (1, 1))
                self.assertEqual(tuple(projection.weight.shape), (32, 1))
                condition = run.Condition("default", "uniform", architecture)
                built = run.build_scalar_model(condition, seed)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
                expected = expected_model.state_dict()
                if architecture == "transformer":
                    for block in built.blocks:
                        self.assertEqual((block.attn.theta, block.attn.rotary_dim, block.attn.position_scale),
                                         (10000., 8, 1.))
                self.assert_state_equal(built.state_dict(), expected)


    def test_counter_initialization_exact_half_displacement(self):
        band = run.CONFIG["transformer_counter_alignment"]["rotary_band"]
        planted_rows = sorted(head * 8 + 2 * band + j for head in range(4) for j in (0, 1))
        for condition in run.CONDITIONS:
            for seed in run.SEEDS:
                base_model = run.build_model(condition.architecture, seed)
                base = {name: value.clone() for name, value in base_model.state_dict().items()}
                initial_rng = torch.random.get_rng_state().clone()
                if condition.architecture == "mamba2" and condition.initialization == "counter_aligned":
                    run.mamba_uniform_endpoint(base_model)
                    endpoint = base_model.state_dict()
                    expected = {name: base[name] + .5 * (endpoint[name] - base[name]) for name in base}
                    self.assertTrue(any(not torch.equal(expected[k], base[k]) for k in base))
                else:
                    expected = base
                self.assertTrue(torch.equal(torch.random.get_rng_state(), initial_rng))
                actual = run.build_scalar_model(condition, seed)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), initial_rng))
                self.assertTrue(all(parameter.requires_grad for parameter in actual.parameters()))
                state = actual.state_dict()
                if condition.architecture == "transformer" and condition.initialization == "counter_aligned":
                    self.assertEqual(set(state), set(expected))
                    changed = sorted(k for k in state if not torch.equal(state[k], expected[k]))
                    self.assertEqual(changed, ["blocks.0.attn.Wk.weight", "blocks.0.attn.Wq.weight"])
                    for name in changed:
                        rows = (state[name] != expected[name]).any(dim=1).nonzero().flatten().tolist()
                        self.assertEqual(rows, planted_rows)
                else:
                    self.assert_state_equal(state, expected)


    def test_transformer_counter_plants_half_slope_rope_ramp(self):
        condition = next(c for c in run.CONDITIONS
                         if c.architecture == "transformer" and c.initialization == "counter_aligned")
        settings = run.CONFIG["transformer_counter_alignment"]
        target = run.LAMBDA * math.log(run.EXP_RETENTION)
        for seed in (7000, 7019):
            default = run.build_scalar_model(run.Condition("d", "exponential", "transformer"), seed)
            planted = run.build_scalar_model(condition, seed)
            # Exact construction: rank-one change along mu, projections onto mu equal to the planted targets.
            with torch.no_grad():
                tokens = torch.from_numpy(run.generate(
                    "exponential", settings["mean_embedding_episodes"],
                    run.rng_seed("counter-aligned-mean", "exponential", seed))["tokens"])
                mu = default.blocks[0].norm1(default.emb(tokens))[:, 1:].mean(dim=(0, 1))
            attn = planted.blocks[0].attn
            omega = attn.theta ** (-2.0 * settings["rotary_band"] / attn.head_dim) / attn.position_scale
            size = math.sqrt(run.LAMBDA * abs(math.log(run.EXP_RETENTION)) / omega * math.sqrt(attn.head_dim))
            band = settings["rotary_band"]
            for name, (even, odd) in (("blocks.0.attn.Wq.weight", (0.0, size)), ("blocks.0.attn.Wk.weight", (size, 0.0))):
                before, after = default.state_dict()[name], planted.state_dict()[name]
                for head in range(attn.n_heads):
                    for row, value in ((head * attn.head_dim + 2 * band, even), (head * attn.head_dim + 2 * band + 1, odd)):
                        change = after[row] - before[row]
                        self.assertAlmostEqual(float(after[row] @ mu), value, places=4, msg=f"{name} row {row}")
                        parallel = float(change @ mu) ** 2 / max(float(change @ change) * float(mu @ mu), 1e-30)
                        self.assertGreater(parallel, 1 - 1e-6, msg=f"{name} row {row} not changed along mu")
            slope = planted_ramp_slope(planted, "exponential", seed)
            self.assertLess(abs(slope - target), .25 * abs(target))
            self.assertLess(slope, 0.0)  # recency: logits fall with lag
            self.assertLess(abs(planted_ramp_slope(default, "exponential", seed)), .1 * abs(target))

    def test_probe_exports_kernel_lag_zero_first(self):
        # A stub model with a known asymmetric kernel must be recovered by the real probe in lag order.
        lags = np.arange(run.T)
        weights = torch.tensor(.3 * .5 ** lags + .01 * np.cos(lags / 7.0), dtype=torch.float32)

        class KnownKernel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(weights.clone())

            def forward(self, tokens):
                x = tokens[..., 0]
                matrix = torch.zeros(x.shape[1], x.shape[1], dtype=x.dtype)
                for t in range(1, x.shape[1]):
                    for s in range(1, t + 1):  # observations only; the leading zero has no coefficient
                        matrix[t, s] = self.w[t - s]
                return x @ matrix.T

        condition = run.Condition("exponential_mamba2", "exponential", "mamba2")
        saved_builder, saved_config = run.build_scalar_model, run.CONFIG
        try:
            run.build_scalar_model = lambda c, s: KnownKernel()
            config = json.loads(json.dumps(saved_config))
            config["probe"].update(episodes=8192, validation_episodes=2048)
            run.CONFIG = config
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                directory = Path(directory)
                source = run.output_path(directory, condition, 7000)
                torch.save(KnownKernel().state_dict(), source.with_suffix(".pt"))
                np.savez_compressed(source, steps=np.array(run.STEPS))
                run.probe_cell(condition, 7000, torch.device("cpu"), directory, False)
                with np.load(run.probe_path(directory, condition, 7000)) as probe:
                    kernel, bayes = probe["kernel"], probe["bayes_kernel"]
        finally:
            run.build_scalar_model, run.CONFIG = saved_builder, saved_config
        # Ridge (fraction 0.01) shrinks the largest coefficients by about 2%; a lag-order error is off by ~30x.
        np.testing.assert_allclose(kernel, weights.numpy(), rtol=.05, atol=2e-3)
        self.assertGreater(kernel[0], kernel[5])
        self.assertAlmostEqual(float(bayes[0]), run.EXP_GAIN)  # Bayes row also lag zero first

    @torch.no_grad()
    def test_mamba_scalar_endpoint_preserves_sparse_accumulator(self):
        model = run.build_model("mamba2", 7000)
        run.mamba_uniform_endpoint(model)
        self.assertEqual(run.CONFIG["mamba_counter_alignment"], {
            "carrier": 32., "count_pre": 24., "state_pre": 24.,
            "gate_pre": 2., "dt": .01,
        })
        torch.testing.assert_close(model.input_proj.weight[:3, 0],
                                   torch.tensor([1., 0., 0.]), rtol=0, atol=0)
        torch.testing.assert_close(model.input_proj.bias[:3],
                                   torch.tensor([0., 32., 0.]), rtol=0, atol=0)
        layer = model.layers[0]
        self.assertEqual((layer.n_heads, layer.headdim, layer.d_state), (4, 16, 16))
        self.assertAlmostEqual(float(torch.nn.functional.softplus(layer.dt_bias[0])), .01, places=8)
        retention = torch.exp(-torch.exp(layer.A_log[0]) *
                              torch.nn.functional.softplus(layer.dt_bias[0]))
        self.assertAlmostEqual(float(retention), math.exp(-1. / run.T**2), places=7)
        self.assertEqual(float(layer.D[0]), 0.)
        for channel in (0, 1, 2, layer.d_inner, layer.d_inner + layer.d_state):
            expected = torch.zeros_like(layer.conv1d.weight[channel])
            expected[0, -1] = 1.
            torch.testing.assert_close(layer.conv1d.weight[channel], expected, rtol=0, atol=0)
            self.assertEqual(float(layer.conv1d.bias[channel]), 0.)
        torch.testing.assert_close(layer.out_proj.weight[2, :3],
                                   torch.tensor([1., -1., 0.]), rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(model.readout.weight).item(), 1)
        self.assertAlmostEqual(float(model.readout.weight[0, 2]), 24. / math.sqrt(2.), places=5)

    def test_scalar_forward_loss_trainability_and_checkpoint_roundtrip(self):
        for condition in run.CONDITIONS:
            model = run.build_scalar_model(condition, 7000)
            bank = run.generate(condition.task, 2, 34)
            tokens = torch.from_numpy(bank["tokens"])
            output = model(tokens)
            self.assertEqual(output.shape, (2, 129))
            target = torch.from_numpy(bank["posterior"]).float()
            optimizer = torch.optim.AdamW(model.parameters(), lr=run.LR)
            loss = ((output[:, 1:] - target)**2).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            torch.nn.utils.clip_grad_norm_(model.parameters(), run.GRAD_CLIP)
            optimizer.step()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.pt"
                torch.save(model.state_dict(), path)
                restored = run.build_scalar_model(condition, 7000)
                restored.load_state_dict(torch.load(path, weights_only=True))
                torch.testing.assert_close(model(tokens), restored(tokens), rtol=0, atol=0)

    def test_scalar_input_causality(self):
        for condition in run.CONDITIONS:
            model = run.build_scalar_model(condition, 7000)
            tokens = torch.from_numpy(run.generate(condition.task, 2, 91)["tokens"])
            changed = tokens.clone()
            changed[:, 65:] += 100.
            with torch.no_grad():
                torch.testing.assert_close(model(tokens)[:, :65], model(changed)[:, :65],
                                           rtol=0, atol=0)

    def test_paired_training_and_evaluation_seed_namespaces(self):
        for task in ("uniform", "exponential"):
            conditions = [c for c in run.CONDITIONS if c.task == task]
            for seed in (7000, 7019):
                for step in (1, 450):
                    banks = [run.generate(c.task, 2, run.rng_seed("train", c.task, seed, step))
                             for c in conditions]
                    for bank in banks[1:]:
                        for name in banks[0]:
                            np.testing.assert_array_equal(bank[name], banks[0][name])
                self.assertNotEqual(run.CONFIG["evaluation_seeds"][task][str(seed)],
                                    run.rng_seed("train", task, seed, 450))

    def test_configured_evaluation_and_initialization_seeds(self):
        for task in ("uniform", "exponential"):
            for seed in (6000, 6001, *run.SEEDS):
                self.assertEqual(run.CONFIG["evaluation_seeds"][task][str(seed)],
                                 run.rng_seed("bank", task, seed))
            for seed in run.SEEDS:
                self.assertEqual(run.CONFIG["transformer_counter_alignment"]["mean_embedding_seeds"][task][str(seed)],
                                 run.rng_seed("counter-aligned-mean", task, seed))

    def test_training_budget_grid_uses_two_paired_seeds(self):
        grid = run.experiment_grid(1800)
        self.assertEqual(len(grid), 8)
        self.assertEqual({seed for _, seed in grid}, {6000, 6001})
        self.assertEqual({c.name for c, _ in grid}, {
            "uniform_transformer", "uniform_mamba2",
            "exponential_transformer", "exponential_mamba2",
        })
        self.assertEqual(len(run.experiment_grid()), 120)

    def test_block_generated_probe_and_held_out_independence(self):
        original = run.CONFIG["probe"]["block_episodes"]
        try:
            run.CONFIG["probe"]["block_episodes"] = 8
            for task in ("uniform", "exponential"):
                bank = run.probe_bank(task, 7000, "fit", 11)
                blocks = [run.generate(task, 8, run.probe_seed(task, 7000, "fit", i))
                          for i in range(2)]
                for name in bank:
                    expected = np.concatenate([part[name] for part in blocks], axis=0)[:11]
                    np.testing.assert_array_equal(bank[name], expected)
                held_out = run.probe_bank(task, 7000, "validation", 8)
                self.assertFalse(np.array_equal(bank["observations"][:8], held_out["observations"]))
        finally:
            run.CONFIG["probe"]["block_episodes"] = original

    def test_ridge_and_r2_match_direct_formula(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(128, 7)) * np.arange(1, 8) + .5
        xv = rng.normal(size=(25, 7)) * np.arange(1, 8) + .8
        coef = rng.normal(size=7)
        y, yv = x @ coef + .7, xv @ coef + .7
        result = run.fit_kernel(x, y, xv, yv, ridge_fraction=.01)
        scale = np.sqrt(np.mean(x*x, axis=0))
        expected = np.linalg.solve(x.T @ x + .01*len(x)*np.diag(scale**2), x.T @ y)
        np.testing.assert_allclose(result["kernel"], expected, atol=2e-14)
        expected_r2 = 1 - np.sum((yv - xv @ expected)**2) / np.sum((yv - yv.mean())**2)
        self.assertAlmostEqual(float(result["validation_r2"]), expected_r2, places=14)
        self.assertEqual(result["kernel"].shape, (7,))
        self.assertGreater(abs(float(result["residual_mean"])), .1)
    def test_zero_ridge_recovers_linear_kernel(self):
        bank = run.generate("exponential", 512, 12)
        validation = run.generate("exponential", 128, 13)
        fit = run.fit_kernel(bank["observations"][:, ::-1], bank["posterior"][:, -1],
                             validation["observations"][:, ::-1], validation["posterior"][:, -1],
                             ridge_fraction=0.)
        np.testing.assert_allclose(fit["kernel"], run.bayes_weights("exponential")[-1, ::-1], atol=2e-14)
        self.assertAlmostEqual(float(fit["validation_r2"]), 1.0, places=14)

    def test_normalized_regret_definition(self):
        prediction = np.array([[1., 2.], [3., 4.]])
        target = np.array([[0., 2.], [4., 3.]])
        self.assertEqual(run.normalized_mse(prediction, target), 3. / 29.)

    def test_figure_bands_resample_training_seeds(self):
        curves = np.arange(10, dtype=float)[:, None] * np.array([[1., 2., 4.]])
        indices = np.random.default_rng(20260808).integers(0, 10, size=(2000, 10))
        expected = np.quantile(curves[indices].mean(axis=1), [.025, .975], axis=0)
        np.testing.assert_array_equal(plot.interval(curves), expected)
        np.testing.assert_array_equal(plot.interval(curves), plot.interval(curves))
        np.testing.assert_array_equal(plot.interval(np.ones((10, 3))), np.ones((2, 3)))


if __name__ == "__main__":
    unittest.main()
