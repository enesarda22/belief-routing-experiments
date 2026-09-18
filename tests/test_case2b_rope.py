"""Frozen RoPE grid, shared-parent continuation, and selection checks."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch


SPEC = importlib.util.spec_from_file_location(
    "content_routing_run", Path(__file__).resolve().parents[1]
    / "experiments/content_routing/run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


class Case2bRoPETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = run.load_config()

    def test_full_grid_and_disjoint_bank_seeds(self):
        heatmap = run.experiment_grid("transformer_mechanisms", self.cfg)
        scaling = run.experiment_grid("resource_scaling", self.cfg)
        self.assertEqual(len(heatmap), 240)
        self.assertEqual(sum(c["family"] == "transformer" for c in scaling), 1320)
        self.assertEqual(sum(c["family"] == "mamba2" for c in scaling), 1272)
        self.assertEqual(len(run.experiment_grid("mamba_mechanisms", self.cfg)), 1152)
        self.assertEqual(self.cfg["mechanism_heatmaps"]["transformer"]["context_lengths"],
                         [16, 20, 24, 28, 32, 33, 36, 40, 48, 63, 64, 128, 256])
        for cell in scaling:
            if cell["family"] == "transformer":
                self.assertEqual(run.transformer_bank_spec("selection", cell, self.cfg),
                                 {"seed": 1031000 + cell["R"] - 32, "episodes": 256})
                self.assertEqual(run.transformer_bank_spec("fresh", cell, self.cfg),
                                 {"seed": 991209281 + cell["R"] - 32, "episodes": 2048})
                self.assertEqual(cell["stream_base"], 191000000 + cell["seed"] * 1000000)

    def test_mechanisms_share_weights_and_no_lag_bias(self):
        for width in (2, 6, 10, 16):
            models = [run.transformer_mechanism_model(
                {"Hd": width, "L": 16, "mechanism": mechanism, "initialization": 926091211},
                35, self.cfg, torch.device("cpu")) for mechanism in ("softmax", "linear")]
            a, b = (model.state_dict() for model in models)
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))
            self.assertFalse(any(key.endswith(".p") for key in a))
            self.assertEqual(models[0].blocks[0].attn.rotary_dim, 2 * ((width // 2) // 2))

    def test_restored_adam_matches_uninterrupted_and_parent_is_immutable(self):
        cfg = self.cfg
        cell = {"Hd": 4, "L": 16, "mechanism": "softmax", "initialization": 926091211,
                "lr": 0.001}
        batch = run.generate_staggered(2, 81, 10, 8, 32, cfg)
        model = run.transformer_mechanism_model(cell, batch["tokens"].shape[-1],
                                               cfg, torch.device("cpu"))
        optimizer = run.transformer_optimizer(model, cell, cfg)
        run._transformer_update(model, optimizer, batch, 1, cfg)
        parent = run.training_state(model, optimizer, 1)
        saved_parent = copy.deepcopy(parent)
        run._transformer_update(model, optimizer, batch, 2, cfg)
        expected = run.training_state(model, optimizer, 2)
        child = run.transformer_mechanism_model(cell, batch["tokens"].shape[-1],
                                               cfg, torch.device("cpu"))
        child_optimizer = run.transformer_optimizer(child, cell, cfg)
        run.restore_training_state(child, child_optimizer, parent, torch.device("cpu"))
        run._transformer_update(child, child_optimizer, batch, 2, cfg)
        actual = run.training_state(child, child_optimizer, 2)
        for key in expected["model"]:
            self.assertTrue(torch.equal(actual["model"][key], expected["model"][key]))
        for index, state in expected["optimizer"]["state"].items():
            for key, value in state.items():
                self.assertTrue(torch.equal(actual["optimizer"]["state"][index][key], value))
                self.assertTrue(torch.equal(parent["optimizer"]["state"][index][key],
                                            saved_parent["optimizer"]["state"][index][key]))

    def test_small_shared_parent_run_preserves_final_protocol(self):
        cfg = self.cfg
        cfg["task"]["sequence_length"] = 32
        cfg["shared_training"].update(batch_size=2, validation_episodes=4)
        cfg["transformer_training"].update(parent_context=16, parent_step=2, steps=4,
                                            checkpoints=[1, 2, 3, 4], fresh_episodes=4)
        cfg["mechanism_heatmaps"]["transformer"].update(
            candidate_keys=8, context_lengths=[8, 16])
        cell = next(c for c in run.experiment_grid("transformer_mechanisms", cfg)
                    if c["mechanism"] == "softmax")
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "group"
            result = run.train_transformer_group("transformer_mechanisms", 0, cell,
                                                  cfg, torch.device("cpu"), directory)
            self.assertEqual(result["parent"]["status"], "complete")
            self.assertNotIn("fresh_final", result["parent"])
            for child in result["children"]:
                self.assertEqual(child["status"], "complete")
                self.assertEqual(child["inherited_optimizer_updates"], 2)
                self.assertEqual(child["global_step"], 4)
                self.assertEqual(child["score"], child["validation"]["4"])
                run.audit_transformer_endpoint(child, cfg)
            self.assertEqual(result["children"][0]["parent_sha256"],
                             result["children"][1]["parent_sha256"])
            with self.assertRaises(FileExistsError):
                run.train_transformer_group("transformer_mechanisms", 0, cell,
                                              cfg, torch.device("cpu"), directory)

    def test_selection_and_width_frontier_never_use_fresh_scores(self):
        records = [
            {"status": "complete", "cell": {"seed": 0, "lr": 0.001}, "score": 0.81,
             "fresh_final": {"score": 0.1}},
            {"status": "complete", "cell": {"seed": 1, "lr": 0.001}, "score": 0.8,
             "fresh_final": {"score": 0.99}},
            {"status": "failed", "cell": {"seed": 2, "lr": 0.001}, "score": None,
             "validation": {"3000": 0.99}},
        ]
        self.assertIs(run.select_transformer(records), records[0])
        pixels = [{"Hd": width, "winner": {"selection_score": val, "fresh_score": fresh}}
                  for width, val, fresh in ((4, 0.79, 0.99), (8, 0.81, 0.1), (10, 0.9, 0.99))]
        frontier = run.transformer_frontier(pixels, 0.8)
        self.assertEqual(frontier["width"], 8)
        self.assertFalse(frontier["fresh_confirmed"])
        self.assertFalse(frontier["floor_censored"])
        self.assertFalse(frontier["ceiling_censored"])


if __name__ == "__main__":
    unittest.main()
