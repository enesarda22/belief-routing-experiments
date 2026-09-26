"""Small, CPU-only contract checks for the reported logistic experiments."""
import copy
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parents[1] / "experiments/practical_case2b/logistic"
previous = {name: sys.modules.pop(name, None) for name in ("task", "models", "curriculum")}
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("logistic_content_run", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
sys.path.pop(0)
for name, module in previous.items():
    sys.modules.pop(name, None)
    if module is not None:
        sys.modules[name] = module


class LogisticContentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = run.load_config()

    def test_only_displayed_mechanism_cells(self):
        cells = self.cfg["cells"]["mechanisms"]
        transformer = [r["key"] for r in cells if r["key"][0] == "transformer"]
        self.assertEqual(len(cells), 142)
        self.assertEqual(len(transformer), 70)
        self.assertEqual({r[2] for r in transformer}, {8, 10, 12, 16, 32})
        self.assertEqual({r[3] for r in transformer}, {16, 24, 32, 40, 63, 64, 256})
        self.assertEqual(len(self.cfg["cells"]["scaling"]), 108)

    def test_exact_shared_groups_are_aliases_not_new_runs(self):
        mechanisms = run.grid("mechanisms", self.cfg)
        scaling = run.grid("scaling", self.cfg)
        aliases = [job for job in scaling if "shared_group" in job]
        self.assertTrue(aliases)
        for job in aliases:
            self.assertEqual(job["cell"], mechanisms[job["shared_group"]]["cell"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            run.train("scaling", aliases[0]["index"], path, torch.device("cpu"))
            self.assertEqual(len(list(path.rglob("shared.json"))), 1)
            self.assertEqual(len(list(path.rglob("*.pt"))), 0)

    def test_fixed_transitions_complete_grid_and_scores(self):
        jobs = [job for job in run.grid("mechanisms", self.cfg)
                if job["cell"]["mechanism"] == "fixed_transitions"]
        self.assertEqual(len(jobs), 760)
        cells = [row for row in self.cfg["cells"]["mechanisms"] if row["key"][1] == "fixed_transitions"]
        self.assertEqual(len(cells), 24)
        candidates = [row for row in run.read(HERE / "data/candidates.json")["mechanisms"]
                      if row["cell"][1] == "fixed_transitions"]
        actual = {(tuple(row["cell"]), row["seed"], row["rate"]) for row in candidates}
        expected = {(tuple(row["key"]), pair["initialization"], rate) for row in cells
                    for pair in self.cfg["mechanism_heatmaps"]["mamba2"]["paired_seeds"] for rate in row["rates"]}
        self.assertEqual(len(actual), len(candidates))
        self.assertEqual(actual, expected)
        tests = [row for row in run.read(HERE / "data/test_results.json") if row["key"][1] == "fixed_transitions"]
        self.assertEqual(len(tests), 24)
        self.assertEqual(sum(row["score"] >= .8 for row in tests), 8)
        self.assertEqual(next(row["test_seed"] for row in cells
                              if row["key"] == ["mamba", "fixed_transitions", 512, 1]), 2026092121)

    def test_fixed_transitions_preserves_full_initialization(self):
        shared = run.models.mamba_model
        cell = dict(Hd=128, d_conv=4, mechanism="full", initialization=1331101)
        torch.manual_seed(41)
        full = shared(cell, 47, self.cfg, self.cfg["mechanism_heatmaps"]["mamba2"], torch.device("cpu"))
        state = torch.get_rng_state().clone()
        torch.manual_seed(41)
        fixed = shared(dict(cell, mechanism="fixed_transitions"), 47, self.cfg,
                       self.cfg["mechanism_heatmaps"]["mamba2"], torch.device("cpu"))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, fixed.state_dict()[name]) for name, value in full.state_dict().items()))
        self.assertTrue(all(block.fixed_transitions for block in fixed.blocks))
        self.assertFalse(any(block.fixed_transitions for block in full.blocks))

    @staticmethod
    def candidate(seed, rate, points, status="complete", family="mamba"):
        return dict(job=dict(family=family, cell=dict(initialization=seed, lr=rate)),
                    curves=[dict(step=s, score=v, checkpoint=f"step_{s:05d}.pt") for s, v in points],
                    status=status, context=None, directory="fixture")

    def test_selection_uses_only_final_validation(self):
        a = self.candidate(1, .003, [(10000, .99), (12000, .8)])
        b = self.candidate(2, .001, [(1000, .4), (12000, .85)])
        chosen = run.choose([a, b])
        self.assertEqual(chosen["score"], .85)
        self.assertEqual(chosen["step"], 12000)

    def test_selection_ties_use_seed_then_rate(self):
        candidates = [self.candidate(seed, rate, [(12000, .8)])
                      for seed, rate in ((2, .001), (1, .003), (1, .001))]
        chosen = run.choose(candidates)
        self.assertEqual((chosen["job"]["cell"]["initialization"], chosen["job"]["cell"]["lr"]), (1, .001))

    def test_entire_divergent_trajectory_is_ineligible(self):
        for family in ("mamba", "transformer"):
            candidate = self.candidate(1, .003, [(1000, .99), (12000, .9)], "diverged", family)
            self.assertIsNone(run.choose([candidate]))
        self.assertIsNone(run.choose([self.candidate(1, .001, [], "blocked_parent")]))

    def test_missing_or_nonfinite_final_is_not_a_numerical_outcome(self):
        for points in ([(10000, .8)], [(12000, float("nan"))], [(12000, float("inf"))],
                       [(12000, .7), (12000, .8)]):
            with self.assertRaises(ValueError):
                run.choose([self.candidate(1, .001, points)])
        with self.assertRaises(ValueError):
            run.choose([self.candidate(1, .001, [], "failed")])

    def test_training_pairing_is_not_an_inference_input(self):
        data = run.task.generate_staggered(2, 71, 10, 8, 16, self.cfg)
        paired = run.curriculum.paired(data["tokens"], data["keys"], self.cfg, 8)
        spans = run.task.staggered_spans(10, 8, self.cfg)
        self.assertEqual(data["tokens"].shape[-1], 37)
        self.assertFalse(np.array_equal(data["tokens"], paired))
        np.testing.assert_array_equal(paired[:, :, spans["mask"][0]], data["arrived"])
        changed = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in data.items()}
        changed["beta"] *= 100
        changed["src_arm"][:] = 0
        np.testing.assert_array_equal(run.task.logistic_oracle(data, self.cfg),
                                      run.task.logistic_oracle(changed, self.cfg))

    def test_banks_match_shared_cells(self):
        seeds = {(study, tuple(row["key"])): row["test_seed"]
                 for study, rows in self.cfg["cells"].items() for row in rows}
        self.assertEqual(seeds["scaling", ("mamba", 32, 1024)],
                         seeds["mechanisms", ("mamba", "full", 1024, 1)])
        self.assertEqual(seeds["mechanisms", ("transformer", "linear", 32, 16)], 2026092421)
        self.assertEqual(seeds["scaling", ("transformer", 128, 24)], 2026092428)

    def test_select_cannot_skip_missing_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                run.select(Path(folder))
            self.assertFalse((Path(folder) / "selections.json").exists())

    def test_train_cannot_continue_after_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            run.write(output / "selections.json", {})
            with patch.object(run, "build", side_effect=AssertionError("No training")):
                with self.assertRaises(RuntimeError):
                    run.train("mechanisms", 0, output, torch.device("cpu"))

    def fixture_results(self, output):
        cfg = copy.deepcopy(self.cfg)
        cfg["cells"] = dict(mechanisms=[dict(key=["mamba", "full", width, 1], rates=[.001, .003], test_seed=2026092121)
                                        for width in (128, 256)],
                            scaling=[dict(key=["mamba", 32, width], rates=[.001, .003], test_seed=2026092121) for width in (128, 256)])
        cfg["mechanism_heatmaps"]["mamba2"]["paired_seeds"] = cfg["mechanism_heatmaps"]["mamba2"]["paired_seeds"][:2]
        cfg["resource_scaling"]["candidate_keys"] = [32]
        for study in ("mechanisms", "scaling"):
            for job in run.grid(study, cfg):
                directory = output / study / f"group_{job['index']:05d}"
                run.write(directory / "config.json", cfg)
                if "shared_group" in job:
                    continue
                cell = job["cell"]
                score = .9 if cell["Hd"] == 256 else (.8 if cell["lr"] == .003 else .7999999999)
                status = "diverged" if cell["Hd"] == 128 and cell["seed"] == 1 and cell["lr"] == .003 else "complete"
                run.write(directory / "trajectory/result.json", dict(job=job, context=None, status=status,
                    curves=[dict(step=1000, score=.99, checkpoint="step_01000.pt"),
                            dict(step=12000, score=score, checkpoint="step_12000.pt")]))
        return cfg

    def test_select_writes_one_winner_candidates_and_validation_frontier(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            cfg = self.fixture_results(output)
            with patch.object(run, "load_config", return_value=cfg), \
                 patch.object(run, "build_model", side_effect=AssertionError("No model needed")):
                run.select(output)
            selected = run.read(output / "selections.json")
            row = selected["mechanisms"][0]
            self.assertEqual((row["validation"], row["seed"], row["rate"]), (.8, 1331101, .003))
            self.assertEqual(row["checkpoint"], "step_12000.pt")
            self.assertEqual(selected["frontiers"], [dict(family="transformer", R=32, Hd=None),
                                                    dict(family="mamba", R=32, Hd=128)])
            candidate_rows = run.read(output / "candidates.json")
            self.assertEqual(len(candidate_rows["mechanisms"]), 8)
            self.assertTrue(all(set(row) == {"cell", "seed", "rate", "score"} for row in candidate_rows["mechanisms"]))
            self.assertEqual(sum(row["score"] is None for row in candidate_rows["mechanisms"]), 1)
            self.assertEqual(selected["mechanisms"][0]["directory"], selected["scaling"][0]["directory"])

    def test_shared_checkpoint_and_bank_are_tested_once(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            cfg = self.fixture_results(output)
            with patch.object(run, "load_config", return_value=cfg):
                run.select(output)
            model, oracle = Mock(), np.full((1, 1), .5)
            with patch.object(run.torch, "load", return_value={"model": {}}), \
                 patch.object(run, "build_model", return_value=model), \
                 patch.object(run, "bank", return_value=({}, oracle)), \
                 patch.object(run.task, "logistic_oracle", return_value=oracle), \
                 patch.object(run, "evaluate", return_value=(.79, None, None)) as inference:
                run.test(output, torch.device("cpu"))
                self.assertEqual(inference.call_count, 2)
                with self.assertRaises(FileExistsError):
                    run.test(output, torch.device("cpu"))
            results = run.read(output / "test_results.json")
            self.assertEqual(len(results), 3)
            self.assertTrue(all(set(row) == {"study", "key", "score"} for row in results))
            selected = run.read(output / "selections.json")
            self.assertEqual(selected["frontiers"][1]["Hd"], 128)  # A failing test does not reselect.

    def test_test_precision_is_set_before_loading_or_inference(self):
        events = []
        previous_matmul = torch.backends.cuda.matmul.allow_tf32
        previous_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            def first_read(path):
                self.assertEqual(events, [("threads", 1), ("precision", "highest")])
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                self.assertFalse(torch.backends.cudnn.allow_tf32)
                raise FileNotFoundError("Stop before any inference")

            with patch.object(run.torch, "set_num_threads", side_effect=lambda n: events.append(("threads", n))), \
                 patch.object(run.torch, "set_float32_matmul_precision", side_effect=lambda p: events.append(("precision", p))), \
                 patch.object(run, "read", side_effect=first_read), \
                 patch.object(run, "build_model", side_effect=AssertionError("No model needed")):
                with self.assertRaises(FileNotFoundError):
                    run.test(Path("fixture"), torch.device("cpu"))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul
            torch.backends.cudnn.allow_tf32 = previous_cudnn

    def test_summarize_uses_minimal_data_without_inference(self):
        template = run.read(HERE / "data/plot_data.json")
        selections = dict(mechanisms=[], scaling=[], frontiers=[])
        tests = []
        for family, panel in template["mechanisms"].items():
            name = "mamba" if family == "mamba2" else family
            for mechanism, matrix in panel["series"].items():
                for i, width in enumerate(panel["y"]):
                    for j, reach in enumerate(panel["x"]):
                        key = [name, mechanism, width, reach]
                        selections["mechanisms"].append(dict(key=key, seed=1, rate=.001, validation=.9))
                        tests.append(dict(study="mechanisms", key=key, score=matrix[i][j]))
        scaling = template["resource_scaling"]
        for family, field in (("transformer", "transformer_Hd"), ("mamba", "mamba2_Hd")):
            for R, width in zip(scaling["R"], scaling[field]):
                selections["frontiers"].append(dict(family=family, R=R, Hd=width))
                if width is not None:
                    key = [family, R, width]
                    selections["scaling"].append(dict(key=key, seed=1, rate=.001, validation=.9))
                    tests.append(dict(study="scaling", key=key, score=.79))
        for width in (8192, 16384):
            key = ["mamba", 128, width]
            selections["scaling"].append(dict(key=key, seed=1, rate=.001, validation=.2))
            tests.append(dict(study="scaling", key=key, score=.2))
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "data", Path(folder) / "output"
            run.write(source / "selections.json", selections)
            run.write(source / "test_results.json", tests)
            run.write(source / "candidates.json", {"scaling": [
                {"cell": ["transformer", 128, 24], "seed": 1, "rate": .001, "score": .2},
                {"cell": ["transformer", 128, 24], "seed": 1, "rate": .003, "score": .5},
                {"cell": ["transformer", 128, 64], "seed": 1, "rate": .001, "score": .9}]})
            printed = io.StringIO()
            with patch.object(run, "build_model", side_effect=AssertionError("No inference")):
                with contextlib.redirect_stdout(printed):
                    run.summarize(source, output)
            per_seed = json.loads(printed.getvalue())["per_seed_best_final_validation"]
            self.assertEqual([(r["Hd"], r["score"]) for r in per_seed], [(24, .5), (64, .9)])
            self.assertEqual(run.read(output / "plot_data.json"), template)
            (output / "plot_data.json").write_text("{}\n")
            with contextlib.redirect_stdout(io.StringIO()):
                run.summarize(source, output)
            self.assertEqual(run.read(output / "plot_data.json"), template)
            tests.append(tests[0])
            (source / "test_results.json").write_text(json.dumps(tests))
            with self.assertRaises(ValueError):
                run.summarize(source, Path(folder) / "invalid")


if __name__ == "__main__":
    unittest.main()
