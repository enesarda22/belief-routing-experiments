"""CPU checks for content routing with Beta--Bernoulli rewards."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch


SPEC = importlib.util.spec_from_file_location(
    "content_routing_run", Path(__file__).resolve().parents[1]
    / "experiments/practical_case2b/beta_bernoulli/run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


class Case2bRoPETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = run.load_config()

    def test_full_grid_and_disjoint_bank_seeds(self):
        heatmap = run.experiment_grid("transformer_mechanisms", self.cfg)
        scaling = run.experiment_grid("resource_scaling", self.cfg)
        self.assertEqual(len(heatmap), 192)
        self.assertEqual(sum(c["family"] == "transformer" for c in scaling), 1320)
        self.assertEqual(sum(c["family"] == "mamba2" for c in scaling), 1272)
        self.assertEqual(len(run.experiment_grid("mamba_mechanisms", self.cfg)), 1152)
        self.assertEqual(self.cfg["mechanism_heatmaps"]["transformer"]["context_lengths"],
                         [16, 24, 32, 40, 63, 64, 256])
        for cell in scaling:
            if cell["family"] == "transformer":
                self.assertEqual(run.transformer_bank_spec(cell, self.cfg),
                                 {"seed": 1031000 + cell["R"] - 32, "episodes": 256})
                key = ["transformer", cell["R"], cell["Hd"]]
                seed = next(row["seed"] for row in self.cfg["test_seeds"]["scaling"] if row["key"] == key)
                self.assertEqual(seed, 991209281 + cell["R"] - 32)
                self.assertEqual(self.cfg["test_episodes"], 2048)
                self.assertEqual(cell["stream_base"], 191000000 + cell["seed"] * 1000000)

    def test_mechanisms_share_weights_and_rotary_dimension(self):
        for width in (2, 6, 10, 16):
            models = [run.transformer_mechanism_model(
                {"Hd": width, "L": 16, "mechanism": mechanism, "initialization": 926091211},
                35, self.cfg, torch.device("cpu")) for mechanism in ("softmax", "linear")]
            a, b = (model.state_dict() for model in models)
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))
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
                                            checkpoints=[1, 2, 3, 4])
        cfg["test_episodes"] = 4
        cfg["mechanism_heatmaps"]["transformer"].update(
            candidate_keys=8, context_lengths=[8, 16])
        cell = next(c for c in run.experiment_grid("transformer_mechanisms", cfg)
                    if c["mechanism"] == "softmax")
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "group"
            result = run.train_transformer_group("transformer_mechanisms", 0, cell,
                                                  cfg, torch.device("cpu"), directory)
            self.assertEqual(result["parent"]["status"], "complete")
            self.assertNotIn("test", result["parent"])
            for child in result["children"]:
                self.assertEqual(child["status"], "complete")
                self.assertEqual(child["inherited_optimizer_updates"], 2)
                self.assertEqual(child["global_step"], 4)
                self.assertEqual(child["score"], child["validation"]["4"])
                self.assertEqual(child["parent_checkpoint"], "parent256/step_00002.pt")
                self.assertTrue((directory / child["branch"] / "step_00004.pt").exists())
            with self.assertRaises(FileExistsError):
                run.train_transformer_group("transformer_mechanisms", 0, cell,
                                              cfg, torch.device("cpu"), directory)

    @staticmethod
    def candidate(identity, rate, values, status="complete"):
        return dict(status=status, cell=dict(initialization=identity, lr=rate),
                    validation=values, directory="fixture")

    def test_transformer_selection_uses_final_validation(self):
        first = self.candidate(1, .001, {"3000": .99, "12000": .7})
        second = self.candidate(2, .001, {"12000": .8})
        failed = self.candidate(3, .001, {"3000": 1.0}, "failed")
        chosen = run.choose([first, second, failed], True, 12000)
        self.assertEqual(chosen["validation"], .8)
        self.assertEqual(chosen["cell"]["initialization"], 2)
        self.assertEqual(chosen["checkpoint"], "fixture/step_12000.pt")

    def test_mamba_selects_finite_scheduled_checkpoints_before_divergence(self):
        first = self.candidate(1, .001, {"3000": .81, "12000": .7}, "finite")
        second = self.candidate(2, .001, {"6000": .9}, "diverged")
        chosen = run.choose([first, second], False, 12000)
        self.assertEqual((chosen["validation"], chosen["step"]), (.9, 6000))
        self.assertIsNone(run.choose([self.candidate(1, .001, {}, "diverged")], False, 12000))

    def test_selection_ties_and_nonterminal_results(self):
        candidates = [self.candidate(seed, rate, {"12000": .8, "6000": .8})
                      for seed, rate in ((2, .001), (1, .003), (1, .001))]
        chosen = run.choose(candidates, False, 12000)
        self.assertEqual((chosen["cell"]["initialization"], chosen["cell"]["lr"], chosen["step"]),
                         (1, .001, 6000))
        with self.assertRaises(ValueError):
            run.choose([self.candidate(1, .001, {}, "running")], False, 12000)

    def test_mamba_test_banks_follow_cell_order(self):
        seeds = {(study, tuple(row["key"])): row["seed"]
                 for study, rows in self.cfg["test_seeds"].items() for row in rows}
        self.assertEqual(seeds["mechanisms", ("mamba2", "ablated", 128, 1)], 2026095000)
        self.assertEqual(seeds["mechanisms", ("mamba2", "full", 2048, 16)], 2026095047)
        self.assertEqual(seeds["scaling", ("mamba2", 64, 256)], 2026091864)

    def test_summarize_bundled_test_data_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with patch.object(run, "_model_for_cell", side_effect=AssertionError("No inference")):
                run.summarize(run.HERE / "data", output)
                (output / "plot_data.json").write_text("{}\n")
                run.summarize(run.HERE / "data", output)
            self.assertEqual(run.read(output / "plot_data.json"), run.read(run.HERE / "data/plot_data.json"))

    def test_summarize_uses_tests_not_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "source", Path(folder) / "output"
            selected = run.read(run.HERE / "data/selections.json")
            measured = run.read(run.HERE / "data/test_results.json")
            for row in selected["mechanisms"]:
                row["validation"] = .123
            run.write(source / "selections.json", selected)
            run.write(source / "test_results.json", measured)
            run.summarize(source, output)
            self.assertEqual(run.read(output / "plot_data.json"), run.read(run.HERE / "data/plot_data.json"))
            measured.append(measured[0])
            (source / "test_results.json").write_text(json.dumps(measured))
            with self.assertRaises(ValueError):
                run.summarize(source, Path(folder) / "invalid")


if __name__ == "__main__":
    unittest.main()
