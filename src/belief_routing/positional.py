"""Training, validation selection, testing, and storage for positional bandits."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from belief_routing.models.practical import Mamba2RegressionModel, TransformerBlockModel
from belief_routing.training import microbatched_update


def write_json(path, value, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cell_key(row):
    return (row["family"], row["depth"], row["Hd"],
            row["L"] if row["family"] == "transformer" else row["d_conv"])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def configure_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def evaluation_chunk(row):
    return max(1, min(32, 4096 // row["L"])) if row["family"] == "transformer" else 64


class PositionalExperiment:
    """A positional bandit with explicit task and initialization functions."""

    def __init__(self, directory, generate, score, transformer_hint, mamba_hint=None):
        self.directory = Path(directory)
        self.cfg = json.loads((self.directory / "config.json").read_text())
        self.generate = generate
        self.score = score
        self.transformer_hint = transformer_hint
        self.mamba_hint = mamba_hint

    def grid(self):
        rows = []
        spec = self.cfg["transformer"]
        for depth, grid in spec["grids"].items():
            for width in grid["Hd"]:
                for seed_index, seed in enumerate(spec["runs"]):
                    for rate_index, rate in enumerate(spec["learning_rates_by_Hd"][str(width)]):
                        heads = max(1, width // 32)
                        rows.append({"index": len(rows), "family": "transformer", "depth": int(depth),
                                     "Hd": width, "L": spec["parent_context"], "heads": heads,
                                     "headdim": width // heads, "run": seed_index, **seed,
                                     "rate_index": rate_index, "learning_rate": rate})
        spec = self.cfg["mamba2"]
        for depth in spec["depths"]:
            for width, dimensions in spec["dimensions"].items():
                width = int(width)
                if dimensions["d_inner"] * dimensions["d_state"] != width or dimensions["d_inner"] % spec["d_model"]:
                    raise ValueError("Mamba dimensions must match Hd and an integer expansion")
                for convolution in spec["d_conv"]:
                    rates = list(spec["learning_rates"])
                    for extra in spec["extra_rates"]:
                        if (depth, width, convolution) == (extra["depth"], extra["Hd"], extra["d_conv"]):
                            rates.extend(extra["rates"])
                    for seed_index, seed in enumerate(spec["runs"]):
                        for rate_index, rate in enumerate(rates):
                            rows.append({"index": len(rows), "family": "mamba2", "depth": depth,
                                         "Hd": width, **dimensions,
                                         "d_conv": convolution, "run": seed_index, **seed,
                                         "rate_index": rate_index, "learning_rate": rate})
        return rows

    def build_transformer(self, row, device, initialize=True):
        seed_everything(row["initialization"])
        spec = self.cfg["transformer"]
        model = TransformerBlockModel(
            d_model=row["Hd"], n_heads=row["heads"],
            L=spec["parent_context"] if initialize else row["L"],
            d_hidden=4 * row["Hd"], n_layers=row["depth"],
            d_in=self.cfg["task"]["input_dimension"], d_out=1,
            rope_theta=spec["rope"]["theta"],
            rope_position_scale=spec["rope"]["position_scale"],
        )
        if initialize:
            self.transformer_hint(model, self.cfg)
        model.L = row["L"]
        for block in model.blocks:
            block.attn.L = row["L"]
        return model.to(device)

    def build_mamba(self, row, device):
        spec = self.cfg["mamba2"]

        def construct(convolution):
            return Mamba2RegressionModel(
                d_model=spec["d_model"], d_state=row["d_state"], n_layers=row["depth"],
                expand=row["d_inner"] // spec["d_model"], headdim=spec["headdim"], ngroups=spec["ngroups"],
                d_conv=convolution, chunk_size=spec["chunk_size"],
                d_in=self.cfg["task"]["input_dimension"], d_out=1)

        seed_everything(row["initialization"])
        template = construct(spec["canonical_initialization_d_conv"]).state_dict()
        seed_everything(row["initialization"])
        model = construct(row["d_conv"])
        state = {}
        for name, value in model.state_dict().items():
            if name.endswith("conv1d.weight"):
                state[name] = torch.zeros_like(value)
                state[name][:, 0, -1] = 1
            elif name.endswith("conv1d.bias"):
                state[name] = torch.zeros_like(value)
            else:
                state[name] = template[name].clone()
        model.load_state_dict(state, strict=True)
        if spec["conv_lag_hint"]:
            self.mamba_hint(model, self.cfg)
        return model.to(device)

    def build_model(self, row, device, initialize=True):
        return (self.build_transformer(row, device, initialize) if row["family"] == "transformer"
                else self.build_mamba(row, device))

    def optimizer(self, model, row):
        spec = self.cfg["training"]["optimizer"]
        return torch.optim.AdamW(model.parameters(), lr=row["learning_rate"],
                                 betas=tuple(spec["betas"]), eps=spec["eps"],
                                 weight_decay=spec["weight_decay"], foreach=False, fused=False)

    def update(self, model, optimizer, row, step):
        batch_size = self.cfg["task"]["training_batch_size"]
        batch = self.generate(batch_size, row["stream_base"] + step, self.cfg, with_oracle=False)
        device = next(model.parameters()).device
        microbatch = min(8, batch_size) if (row["family"] == "transformer"
                     and row["Hd"] == 512 and row["L"] == 256) else batch_size

        def loss(begin, end):
            tokens = torch.from_numpy(batch["tokens"][begin:end]).to(device)
            targets = torch.from_numpy(batch["targets"][begin:end]).to(device)
            mask = batch["scored_mask"]
            mask = mask if mask.ndim == 1 else mask[begin:end]
            mask = torch.from_numpy(mask).to(device)
            values = torch.nn.functional.binary_cross_entropy_with_logits(
                model(tokens).float(), targets, reduction="none")
            return (values[:, mask] if mask.ndim == 1 else values[mask]).mean()

        model.train()
        return microbatched_update(model, optimizer, batch_size, microbatch, loss,
                                   self.cfg["training"]["gradient_clip"])

    def evaluate(self, model, bank, row, device):
        model.eval()
        outputs = []
        with torch.no_grad():
            for begin in range(0, len(bank["tokens"]), evaluation_chunk(row)):
                tokens = torch.from_numpy(bank["tokens"][begin:begin + evaluation_chunk(row)]).to(device)
                logits = model(tokens)
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError("Nonfinite prediction")
                outputs.append(logits.detach().cpu().numpy())
        model.train()
        score = float(self.score(bank, np.concatenate(outputs)))
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        return score

    def train_branch(self, row, folder, device, bank, parent=None):
        folder.mkdir(parents=True, exist_ok=False)
        transformer = row["family"] == "transformer"
        spec = self.cfg["transformer"] if transformer else self.cfg["training"]
        start = spec["parent_step"] if parent is not None else 0
        end = (spec["final_step"] if parent else spec["parent_step"]) if transformer else spec["steps"]
        checkpoints = spec["checkpoint_steps"] if transformer else spec["checkpoints"]
        record = {"row": row, "status": "running", "step": start, "validation": {}}
        try:
            model = self.build_model(row, device, initialize=parent is None)
            optimizer = self.optimizer(model, row)
            if parent is not None:
                state = torch.load(parent, map_location="cpu", weights_only=False)
                if state["step"] != start or state["row"] != {**row, "L": spec["parent_context"]}:
                    raise ValueError("Wrong continuation checkpoint")
                model.load_state_dict(state["model"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                restore_rng(state["rng"], device)
                record["validation"][str(start)] = self.evaluate(model, bank, row, device)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": rng_state(), "step": start, "row": row}, folder / f"step_{start:05d}.pt")
            for step in range(start + 1, end + 1):
                self.update(model, optimizer, row, step)
                record["step"] = step
                if step in checkpoints:
                    record["validation"][str(step)] = self.evaluate(model, bank, row, device)
                    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "rng": rng_state(), "step": step, "row": row},
                               folder / f"step_{step:05d}.pt")
                    print(json.dumps({"cell": cell_key(row), "step": step,
                                      "validation": record["validation"][str(step)]}), flush=True)
            record["status"] = "complete"
        except FloatingPointError as error:
            record.update(status="diverged", error=str(error))
        except Exception as error:
            record.update(status="failed", error=str(error))
            raise
        finally:
            write_json(folder / "result.json", record)
        return record

    def train(self, index, output, device_name):
        row = self.grid()[index]
        device = configure_device(device_name)
        folder = output / f"{row['family']}_{index:04d}"
        prefix = "transformer" if row["family"] == "transformer" else "mamba"
        spec = self.cfg["task"][f"{prefix}_selection_bank"]
        bank = self.generate(spec["episodes"], spec["seed"], self.cfg)
        if row["family"] == "mamba2":
            return self.train_branch(row, folder, device, bank)
        folder.mkdir(parents=True, exist_ok=False)
        parent = self.train_branch(row, folder / "parent256", device, bank)
        for context in self.cfg["transformer"]["context_lengths"]:
            child = {**row, "L": context}
            destination = folder / f"context_{context}"
            if parent["status"] == "complete":
                self.train_branch(child, destination, device, bank,
                                  folder / "parent256" / f"step_{self.cfg['transformer']['parent_step']:05d}.pt")
            else:
                write_json(destination / "result.json", {"row": child, "status": "diverged",
                                                         "step": 0, "validation": {}})
        return {"index": index, "status": "complete"}

    def records(self, output):
        for row in self.grid():
            folder = output / f"{row['family']}_{row['index']:04d}"
            paths = [(folder, row)] if row["family"] == "mamba2" else [
                (folder / f"context_{context}", {**row, "L": context})
                for context in self.cfg["transformer"]["context_lengths"]]
            for path, expected in paths:
                record = json.loads((path / "result.json").read_text())
                if record["row"] != expected or record["status"] not in ("complete", "diverged"):
                    raise ValueError(f"Incomplete result: {path}")
                yield {**record, "directory": str(path.relative_to(output))}

    def best_candidate(self, records):
        candidates = []
        for record in records:
            if record["status"] == "diverged":
                continue
            row = record["row"]
            if record["status"] != "complete" or record["step"] != self.cfg["training"]["steps"]:
                raise ValueError("Selection needs every completed trajectory")
            steps = self.cfg["selection"][row["family"]]
            for step in steps:
                score = record["validation"][str(step)]
                if not math.isfinite(score):
                    raise ValueError("Nonfinite candidate score")
                candidates.append({"cell": list(cell_key(row)), "seed": row["initialization"],
                                   "rate": row["learning_rate"], "validation": score,
                                   "step": step, "row": row,
                                   "checkpoint": str(Path(record["directory"]) / f"step_{step:05d}.pt")})
        return min(candidates, key=lambda x: (-x["validation"], x["step"], x["row"]["run"],
                                             x["rate"], x["row"]["index"]), default=None)

    def select(self, output):
        for name in ("selected.json", "candidates.json"):
            if (output / name).exists():
                raise FileExistsError(output / name)
        grouped = defaultdict(list)
        candidates = []
        for record in self.records(output):
            row = record["row"]
            grouped[cell_key(row)].append(record)
            candidates.append({"cell": list(cell_key(row)), "seed": row["initialization"],
                               "rate": row["learning_rate"],
                               "score": record["validation"].get(str(self.cfg["training"]["steps"]))
                               if record["status"] == "complete" else None})
        cells = []
        for key, records in grouped.items():
            winner = self.best_candidate(records)
            if winner is None:
                raise ValueError(f"Every candidate diverged in {key}")
            cells.append(winner)
        write_json(output / "selected.json", {"cells": cells}, "x")
        write_json(output / "candidates.json", {"candidates": candidates}, "x")
        return {"cells": len(cells)}

    def test(self, output, device_name):
        if (output / "results.json").exists():
            raise FileExistsError(output / "results.json")
        selected = json.loads((output / "selected.json").read_text())["cells"]
        device = configure_device(device_name)
        reports = []
        for winner in selected:
            family, depth, width, span = winner["cell"]
            spec = self.cfg[family]
            spans = spec["context_lengths"] if family == "transformer" else spec["d_conv"]
            seed = spec["test_seeds"][str(depth)][str(width)][spans.index(span)]
            state = torch.load(output / winner["checkpoint"], map_location="cpu", weights_only=False)
            if state["row"] != winner["row"] or state["step"] != winner["step"]:
                raise ValueError("Selected checkpoint identity differs")
            model = self.build_model(winner["row"], device, initialize=False)
            model.load_state_dict(state["model"], strict=True)
            bank = self.generate(spec["test_episodes"], seed, self.cfg)
            score = self.evaluate(model, bank, winner["row"], device)
            reports.append({k: winner[k] for k in ("cell", "seed", "rate", "validation", "step")})
            reports[-1]["test"] = {"score": score, "episodes": spec["test_episodes"], "seed": seed}
        write_json(output / "results.json", {"cells": reports}, "x")
        return {"cells": len(reports)}

    def summarize(self, results):
        cells = {tuple(c["cell"]): c for c in results["cells"]}
        result = {family: {"panels": {}} for family in ("transformer", "mamba2")}
        for family in result:
            spec = self.cfg[family]
            for depth in (1, 2):
                widths = (spec["grids"][str(depth)]["Hd"] if family == "transformer"
                          else list(map(int, spec["dimensions"])))
                spans = spec["context_lengths"] if family == "transformer" else spec["d_conv"]
                result[family]["panels"][f"D{depth}"] = {"x": spans, "y": widths,
                    "scores": [[cells[(family, depth, width, span)]["test"]["score"]
                                for span in spans] for width in widths]}
        return result

    def statistics(self, results, candidates=None):
        """Report the test-score comparisons used with the heatmaps."""
        cells = results["cells"]
        result = {"threshold": .8, "models": {}}
        for family in ("transformer", "mamba2"):
            result["models"][family] = {}
            for depth in (1, 2):
                group = [c for c in cells if c["cell"][:2] == [family, depth]]
                passed = [c for c in group if c["test"]["score"] >= .8]
                result["models"][family][f"D{depth}"] = {
                    "maximum": max(c["test"]["score"] for c in group),
                    "passing_cells": len(passed),
                    "smallest_successful_Hd": min((c["cell"][2] for c in passed), default=None),
                    "span17": [{"Hd": c["cell"][2], "score": c["test"]["score"]}
                               for c in group if c["cell"][3] == 17]}
        if candidates is not None:
            result["per_seed_validation"] = []
            keys = sorted({tuple(c["cell"]) for c in candidates["candidates"]
                           if c["cell"][:2] == ["transformer", 2] and c["cell"][3] == 256})
            for key in keys:
                group = [c for c in candidates["candidates"] if tuple(c["cell"]) == key]
                scores = {str(seed): max((c["score"] for c in group
                          if c["seed"] == seed and c["score"] is not None), default=None)
                          for seed in sorted({c["seed"] for c in group})}
                result["per_seed_validation"].append({"cell": list(key), "scores": scores,
                    "passing_seeds": sum(score is not None and score >= .8 for score in scores.values()),
                    "seeds": len(scores)})
        return result

    def model_storage(self, family, depth, width, span):
        kv_cache = recurrent_state = convolution_buffer = 0
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            if family == "transformer":
                spec = self.cfg["transformer"]["rope"]
                model = TransformerBlockModel(d_model=width, n_heads=max(1, width // 32), L=span,
                    d_hidden=4 * width, n_layers=depth, d_in=self.cfg["task"]["input_dimension"], d_out=1,
                    rope_theta=spec["theta"], rope_position_scale=spec["position_scale"])
                kv_cache = sum(block.attn.L * (block.attn.Wk.out_features + block.attn.Wv.out_features)
                               for block in model.blocks)
            else:
                spec = self.cfg["mamba2"]
                dimensions = spec["dimensions"][str(width)]
                model = Mamba2RegressionModel(d_model=spec["d_model"], d_state=dimensions["d_state"],
                    n_layers=depth, expand=dimensions["d_inner"] // spec["d_model"], headdim=spec["headdim"],
                    ngroups=spec["ngroups"], d_conv=span, chunk_size=spec["chunk_size"],
                    d_in=self.cfg["task"]["input_dimension"], d_out=1)
                recurrent_state = sum(layer.n_heads * layer.headdim * layer.d_state for layer in model.layers)
                convolution_buffer = sum(layer.conv1d.in_channels * layer.conv1d.kernel_size[0]
                                         for layer in model.layers)
            parameters = sum(parameter.numel() for parameter in model.parameters())
        return dict(parameters=parameters, kv_cache=kv_cache, recurrent_state=recurrent_state,
                    convolution_buffer=convolution_buffer,
                    total=parameters + kv_cache + recurrent_state + convolution_buffer)

    def memory(self, data):
        result = {"threshold": .8, "units": "scalar entries per sequence"}
        for family in ("transformer", "mamba2"):
            successes = []
            for name, panel in data[family]["panels"].items():
                depth = int(name[1:])
                for width, scores in zip(panel["y"], panel["scores"]):
                    for span, score in zip(panel["x"], scores):
                        if score is not None and score >= .8:
                            successes.append({"depth": depth, "Hd": width,
                                "L" if family == "transformer" else "d_conv": span,
                                "score": score, **self.model_storage(family, depth, width, span)})
            result[family] = min(successes, key=lambda c: c["total"], default=None)
        result["ratio"] = result["transformer"]["total"] / result["mamba2"]["total"]
        return result

    def main(self):
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        commands.add_parser("list")
        default = self.directory.parents[2] / "outputs/positional_routing" / self.directory.name
        for name in ("train", "select", "test"):
            command = commands.add_parser(name)
            command.add_argument("--output", type=Path, default=default)
            if name in ("train", "test"):
                command.add_argument("--device", default="cuda")
            if name == "train":
                command.add_argument("--index", required=True, type=int)
        summary = commands.add_parser("summarize")
        summary.add_argument("--input", type=Path, default=self.directory / "data/paper_results.json")
        summary.add_argument("--output", type=Path, default=default / "plot_data.json")
        memory = commands.add_parser("memory")
        memory.add_argument("--data", type=Path, default=self.directory / "data/paper_heatmap.json")
        args = parser.parse_args()
        torch.set_num_threads(1)
        if args.command == "list":
            result = {"training_jobs": len(self.grid())}
        elif args.command == "train":
            result = self.train(args.index, args.output, args.device)
        elif args.command == "select":
            result = self.select(args.output)
        elif args.command == "test":
            result = self.test(args.output, args.device)
        elif args.command == "summarize":
            results = json.loads(args.input.read_text())
            write_json(args.output, self.summarize(results))
            candidate_path = args.input.parent / "candidates.json"
            candidates = json.loads(candidate_path.read_text()) if candidate_path.is_file() else None
            result = self.statistics(results, candidates)
        else:
            result = self.memory(json.loads(args.data.read_text()))
        print(json.dumps(result, indent=2, allow_nan=False))
