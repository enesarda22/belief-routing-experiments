"""Small continuation and reporting checks; no sweep or accelerator required."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


DIRECTORY = Path(__file__).resolve().parents[1] / "experiments" / "positional_routing"
sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location("case2a_rope_run", DIRECTORY / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)
sys.path.pop(0)


class Case2aRoPETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = run.load_config()
        self.row = next(row for row in run.experiment_grid(self.cfg)
                        if row["family"] == "transformer" and row["depth"] == 2
                        and row["Hd"] == 4 and row["run"] == 0 and row["rate_index"] == 0)

    def small_config(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["task"].update(sequence_length=33, training_batch_size=2)
        cfg["task"]["transformer_selection_bank"]["episodes"] = 2
        cfg["task"]["transformer_audit_bank"]["episodes"] = 2
        cfg["transformer"].update(parent_step=2, final_step=4,
                                  checkpoint_steps=[1, 2, 3, 4], context_lengths=[16, 17, 256])
        return cfg

    def test_full_grid_and_native_start(self):
        rows = run.experiment_grid(self.cfg)
        self.assertEqual(len(rows), 1650)
        self.assertEqual(sum(row["family"] == "transformer" for row in rows), 210)
        self.assertEqual(self.cfg["transformer"]["context_lengths"],
                         [8, 9, 12, 15, 16, 17, 18, 24, 32, 64, 128, 256])
        model = run.build_transformer(self.row, self.cfg, torch.device("cpu"))
        run.check_start(self.row, model, self.cfg)
        self.assertEqual(model.L, 256)
        self.assertFalse(any("attn.p" in name for name in model.state_dict()))

    def test_every_context_inherits_same_model_adam_and_rng(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as directory:
            report = run.train_transformer_group(self.row, cfg, Path(directory), "cpu")
            self.assertEqual(report["status"], "complete")
            folder = Path(directory) / f"transformer_{self.row['index']:04d}"
            parent = torch.load(folder / "parent256" / "step_00002.pt", weights_only=False)
            for context in cfg["transformer"]["context_lengths"]:
                row = {**self.row, "L": context}
                model = run.build_transformer(row, cfg, torch.device("cpu"), initialize=False)
                model.load_state_dict(parent["model"])
                optimizer = torch.optim.AdamW(model.parameters(), lr=row["learning_rate"],
                    betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False, fused=False)
                optimizer.load_state_dict(copy.deepcopy(parent["optimizer"]))
                run.restore_rng(parent["rng"], torch.device("cpu"))
                run.transformer_update(model, optimizer, row, cfg, 3)
                saved = torch.load(folder / f"warm{context}" / "step_00003.pt", weights_only=False)
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, saved["model"][key]), (context, key))
                for key, state in optimizer.state_dict()["state"].items():
                    for field, value in state.items():
                        self.assertTrue(torch.equal(value, saved["optimizer"]["state"][key][field]))
                self.assertTrue(torch.equal(torch.get_rng_state(), saved["rng"]["torch_cpu"]))
                result = json.loads((folder / f"warm{context}" / "result.json").read_text())
                self.assertEqual(result["new_optimizer_updates"], 2)
                self.assertEqual(result["inherited_optimizer_updates"], 2)
                self.assertEqual(result["parent_checkpoint"], "parent256/step_00002.pt")

    def test_final_validation_not_fresh_or_earlier_checkpoint_selects(self):
        def record(seed, validation, fresh):
            return {"row": {**self.row, "run": seed}, "status": "complete",
                    "validation": {"6000": 1000.0, "12000": validation},
                    "fresh_final": {"score": fresh, "excess_kl_by_episode": [1 - fresh] * 2,
                                    "baseline_kl_by_episode": [1.0, 1.0]}}
        records = [record(0, 0.5, 0.99), record(1, 0.6, 0.2)]
        selected = run.transformer_winner(records)
        self.assertEqual(selected["run"], 1)
        self.assertEqual(selected["fresh"], 0.2)
        summary = run.transformer_seed_summary(records, 3)
        self.assertIsNone(summary["mean"])
        self.assertEqual(summary["available_count"], 2)
        self.assertIsNone(summary["per_seed"][2])

    def test_parent_numerical_failure_blocks_all_children_without_retry(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as directory, patch.object(
                run, "transformer_update", side_effect=FloatingPointError("test")) as update:
            report = run.train_transformer_group(self.row, cfg, Path(directory), "cpu")
            self.assertEqual(report["status"], "complete_with_failures")
            self.assertEqual(update.call_count, 1)
            self.assertEqual(report["branches"], {"parent256": "failed", "warm16": "blocked_parent",
                                                  "warm17": "blocked_parent", "warm256": "blocked_parent"})
            with self.assertRaises(FileExistsError):
                run.train_transformer_group(self.row, cfg, Path(directory), "cpu")

    def test_small_end_to_end_training_and_summary(self):
        cfg = self.small_config()
        cfg["transformer"]["grids"] = {"2": {"Hd": [4]}}
        cfg["transformer"]["runs"] = cfg["transformer"]["runs"][:1]
        cfg["transformer"]["learning_rates_by_Hd"]["4"] = [0.0001]
        cfg["mamba2"].update(Hd=[32], d_conv=[17], depths=[1], learning_rates=[0.0001])
        cfg["mamba2"]["runs"] = cfg["mamba2"]["runs"][:1]
        cfg["task"]["mamba_selection_bank"]["episodes"] = 2
        cfg["task"]["mamba_audit_bank"]["episodes"] = 2
        cfg["training"].update(steps=2, checkpoints=[1, 2])
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "load_config", return_value=cfg):
            root = Path(directory)
            run.train(0, root, "cpu")
            run.train(1, root, "cpu")
            summary = run.summarize(root, root / "plot_data.json")
            panel = summary["transformer"]["panels"]["D2"]
            self.assertEqual(panel["x"], [16, 17, 256])
            self.assertEqual(panel["y"], [4])
            self.assertEqual(panel["display"], "fresh")
            self.assertEqual(len(panel["fresh"][0]), 3)
            for index, cell in enumerate(panel["seed_results"][0]):
                self.assertEqual(cell["mean"], panel["fresh"][0][index])
                self.assertEqual(cell["candidate_status_counts"]["complete"], 1)
            self.assertEqual(summary["mamba2"]["panels"]["D1"]["x"], [17])


if __name__ == "__main__":
    unittest.main()
