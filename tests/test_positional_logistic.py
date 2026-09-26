"""Task, initialization, and optimizer checks for positional logistic bandits."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

from belief_routing.positional import restore_rng, rng_state

HERE = Path(__file__).resolve().parents[1] / "experiments/positional_routing/logistic"
sys.path.insert(0, str(HERE))
cached = {name: sys.modules.pop(name, None) for name in ("task", "initialization")}
spec = importlib.util.spec_from_file_location("positional_logistic_run", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
initialization = sys.modules["initialization"]
for name, module in cached.items():
    sys.modules.pop(name, None)
    if module is not None:
        sys.modules[name] = module
sys.path.pop(0)


class PositionalLogisticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.experiment = copy.copy(run.experiment)
        self.experiment.cfg = copy.deepcopy(run.experiment.cfg)
        self.cfg = self.experiment.cfg

    def test_task_tokens_and_arrival_filter(self):
        self.cfg["task"]["sequence_length"] = 33
        first = run.generate(2, 23, self.cfg)
        second = run.generate(2, 23, self.cfg, with_oracle=False)
        for name in ("tokens", "targets", "actions", "contexts", "scored_mask"):
            np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(first["tokens"].shape, (2, 33, 63))
        self.assertFalse(first["tokens"][:, :16, 60:62].any())
        np.testing.assert_array_equal(first["tokens"][:, 16:, 60], 2 * first["rewards"][:, :-16] - 1)
        np.testing.assert_allclose(first["oracle"][:, :16], .5, atol=1e-14)

    def test_score_clips_saturated_finite_predictions(self):
        bank = {"oracle": np.array([[.6, .4]]), "scored_mask": np.array([[True, True]])}
        logits = np.array([[40., -40.]])
        expected = run.bayes_normalized_score(
            bank["oracle"], np.clip(run.sigmoid(logits), 1e-12, 1 - 1e-12),
            bank["scored_mask"])
        self.assertTrue(np.isfinite(run.score(bank, logits)))
        self.assertEqual(run.score(bank, logits), expected)

    def test_signed_margin_and_trainability(self):
        for width in (4, 8, 16, 32):
            design = initialization.geometry(width)
            self.assertEqual(design["signed_margin"] > 0, width != 4)
            self.assertAlmostEqual(abs(design["signed_margin"]) * design["logit_scale"], 8)
            row = next(r for r in self.experiment.grid()
                       if r["family"] == "transformer" and r["depth"] == 2 and r["Hd"] == width)
            model = self.experiment.build_model(row, torch.device("cpu"))
            self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_mamba_lag_hint_support(self):
        for convolution in (16, 17):
            row = next(r for r in self.experiment.grid() if r["family"] == "mamba2"
                       and r["depth"] == 1 and r["Hd"] == 32 and r["d_conv"] == convolution)
            model = self.experiment.build_model(row, torch.device("cpu"))
            weights = model.layers[0].conv1d.weight
            self.assertEqual(torch.count_nonzero(weights).item(),
                             weights.shape[0] * (1 if convolution == 16 else 2))
            self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_mamba_dimensions_match_recurrent_width(self):
        for depth in (1, 2):
            for width in map(int, self.cfg["mamba2"]["dimensions"]):
                row = next(r for r in self.experiment.grid() if r["family"] == "mamba2"
                           and r["depth"] == depth and r["Hd"] == width)
                model = self.experiment.build_model(row, torch.device("cpu"))
                self.assertEqual(sum(layer.n_heads * layer.headdim * layer.d_state
                                     for layer in model.layers), depth * width)
                self.assertEqual(model.layers[0].d_inner, row["d_inner"])

    def test_summarize_uses_test_scores(self):
        results = json.loads((HERE / "data/paper_results.json").read_text())
        expected = json.loads((HERE / "data/paper_heatmap.json").read_text())
        self.assertEqual(self.experiment.summarize(results), expected)
        changed = copy.deepcopy(results)
        changed["cells"][0]["validation"] = 100.0
        self.assertEqual(self.experiment.summarize(changed), expected)

    def test_test_banks_are_configured_per_cell(self):
        cells = json.loads((HERE / "data/paper_results.json").read_text())["cells"]
        for cell in cells:
            family, depth, width, span = cell["cell"]
            spec = self.cfg[family]
            spans = spec["context_lengths"] if family == "transformer" else spec["d_conv"]
            self.assertEqual(spec["test_seeds"][str(depth)][str(width)][spans.index(span)],
                             cell["test"]["seed"])
            self.assertEqual(spec["test_episodes"], cell["test"]["episodes"])

    def test_selection_and_tests_are_create_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "selected.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                self.experiment.select(root)
            (root / "results.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                self.experiment.test(root, "cpu")

    def test_seed_summary_uses_validation_not_test(self):
        results = json.loads((HERE / "data/paper_results.json").read_text())
        candidates = {"candidates": [
            {"cell": ["transformer", 2, 32, 256], "seed": 1, "rate": .001, "score": .81},
            {"cell": ["transformer", 2, 32, 256], "seed": 1, "rate": .003, "score": .6},
            {"cell": ["transformer", 2, 32, 256], "seed": 2, "rate": .001, "score": .79},
            {"cell": ["transformer", 2, 32, 256], "seed": 3, "rate": .001, "score": None}]}
        summary = self.experiment.statistics(results, candidates)["per_seed_validation"][0]
        self.assertEqual(summary["scores"], {"1": .81, "2": .79, "3": None})
        self.assertEqual((summary["passing_seeds"], summary["seeds"]), (1, 3))

    def test_continuation_preserves_adam_and_rng(self):
        self.cfg["task"].update(sequence_length=33, training_batch_size=2)
        self.cfg["transformer"].update(parent_step=2, final_step=4, checkpoint_steps=[1, 2, 3, 4])
        row = next(r for r in self.experiment.grid()
                   if r["family"] == "transformer" and r["depth"] == 2 and r["Hd"] == 4)
        bank = run.generate(2, 23, self.cfg)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.experiment.train_branch(row, root / "parent", torch.device("cpu"), bank)
            parent = torch.load(root / "parent/step_00002.pt", weights_only=False)
            child_row = {**row, "L": 17}
            self.experiment.train_branch(child_row, root / "child", torch.device("cpu"), bank,
                                         root / "parent/step_00002.pt")
            boundary = torch.load(root / "child/step_00002.pt", weights_only=False)
            for name, value in parent["model"].items():
                self.assertTrue(torch.equal(value, boundary["model"][name]))
            model = self.experiment.build_model(child_row, torch.device("cpu"), initialize=False)
            model.load_state_dict(parent["model"])
            optimizer = self.experiment.optimizer(model, child_row)
            optimizer.load_state_dict(copy.deepcopy(parent["optimizer"]))
            restore_rng(parent["rng"], torch.device("cpu"))
            self.experiment.update(model, optimizer, child_row, 3)
            third = torch.load(root / "child/step_00003.pt", weights_only=False)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, third["model"][name]))
            for name, values in optimizer.state_dict()["state"].items():
                for key, value in values.items():
                    self.assertTrue(torch.equal(value, third["optimizer"]["state"][name][key]))
            self.assertTrue(torch.equal(rng_state()["torch_cpu"], third["rng"]["torch_cpu"]))

    def test_only_final_validation_selects(self):
        self.cfg["selection"] = {"transformer": [12000], "mamba2": [12000]}
        row = next(r for r in self.experiment.grid() if r["family"] == "mamba2")
        records = [
            {"row": {**row, "run": 0}, "status": "complete", "step": 12000,
             "validation": {"3000": .99, "6000": .9, "12000": .1}, "directory": "a"},
            {"row": {**row, "run": 1}, "status": "complete", "step": 12000,
             "validation": {"3000": .2, "6000": .3, "12000": .4}, "directory": "b"},
            {"row": {**row, "run": 2}, "status": "diverged", "step": 6000,
             "validation": {"3000": 1.}, "directory": "c"},
        ]
        selected = self.experiment.best_candidate(records)
        self.assertEqual(selected["row"]["run"], 1)
        self.assertEqual(selected["step"], 12000)


if __name__ == "__main__":
    unittest.main()
