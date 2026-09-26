"""Beta posterior, RoPE initialization, and checkpoint selection checks."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

DIRECTORY = Path(__file__).resolve().parents[1] / "experiments/positional_routing/beta_bernoulli"
sys.path.insert(0, str(DIRECTORY))
spec = importlib.util.spec_from_file_location("case2a_rope_run", DIRECTORY / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
sys.path.pop(0)


class Case2aRoPETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.experiment = copy.copy(run.experiment)
        self.experiment.cfg = copy.deepcopy(run.experiment.cfg)
        self.row = next(row for row in self.experiment.grid()
                        if row["family"] == "transformer" and row["depth"] == 2
                        and row["Hd"] == 4 and row["run"] == 0 and row["rate_index"] == 0)

    def test_beta_prediction_uses_arrived_rewards(self):
        actions = np.zeros((1, 5), dtype=np.int64)
        rewards = np.array([[1, 0, 1, 1, 0]], dtype=np.float64)
        actual = run.exact_beta_filter(actions, rewards, 2, 1)
        np.testing.assert_allclose(actual, [[.5, .5, 2 / 3, .5, 3 / 5]])
        changed = rewards.copy()
        changed[:, 3:] = 1 - changed[:, 3:]
        np.testing.assert_array_equal(actual, run.exact_beta_filter(actions, changed, 2, 1))

    def test_rope_hint_preserves_trainability(self):
        model = self.experiment.build_model(self.row, torch.device("cpu"))
        self.assertEqual(model.L, 256)
        self.assertFalse(any("attn.p" in name for name in model.state_dict()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_mamba_convolutions_start_as_identities(self):
        row = next(r for r in self.experiment.grid() if r["family"] == "mamba2" and r["depth"] == 2)
        model = self.experiment.build_model(row, torch.device("cpu"))
        for layer in model.layers:
            weights = layer.conv1d.weight.detach()
            self.assertTrue(torch.equal(weights[:, 0, -1], torch.ones_like(weights[:, 0, -1])))
            self.assertFalse(weights[:, :, :-1].any())
            self.assertFalse(layer.conv1d.bias.any())

    def test_mamba_selects_scheduled_validation_checkpoint(self):
        self.experiment.cfg["selection"] = {"transformer": [12000], "mamba2": [3000, 6000, 12000]}
        row = next(r for r in self.experiment.grid() if r["family"] == "mamba2")
        records = [
            {"row": row, "status": "complete", "step": 12000, "directory": "a",
             "validation": {"3000": .7, "6000": .9, "12000": .8}},
            {"row": {**row, "run": 1}, "status": "complete", "step": 12000, "directory": "b",
             "validation": {"3000": .6, "6000": .7, "12000": .85}},
        ]
        winner = self.experiment.best_candidate(records)
        self.assertEqual(winner["step"], 6000)
        self.assertEqual(winner["validation"], .9)

    def test_summarize_reports_test_scores(self):
        results = json.loads((DIRECTORY / "data/paper_results.json").read_text())
        expected = json.loads((DIRECTORY / "data/paper_heatmap.json").read_text())
        self.assertEqual(self.experiment.summarize(results), expected)

    def test_test_banks_are_configured_per_cell(self):
        cells = json.loads((DIRECTORY / "data/paper_results.json").read_text())["cells"]
        for cell in cells:
            family, depth, width, span = cell["cell"]
            spec = self.experiment.cfg[family]
            spans = spec["context_lengths"] if family == "transformer" else spec["d_conv"]
            self.assertEqual(spec["test_seeds"][str(depth)][str(width)][spans.index(span)],
                             cell["test"]["seed"])
            self.assertEqual(spec["test_episodes"], cell["test"]["episodes"])


if __name__ == "__main__":
    unittest.main()
