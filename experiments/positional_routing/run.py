"""Reproduce Case 2.a: RoPE Transformer continuation groups and retained Mamba runs."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

from tpomdp.models.practical import Mamba2RegressionModel, TransformerBlockModel
from tpomdp.models.practical.rope import replace_attention

from lag_initialization import initialize_lag_head


def load_config() -> dict:
    return json.loads((HERE / "config.json").read_text())


# ---------------------------------------------------------------------------
# Delayed Bernoulli-bandit task and score


def exact_beta_filter(actions: np.ndarray, rewards: np.ndarray,
                      delay: int, arms: int | None = None) -> np.ndarray:
    """Beta(1,1) posterior predictive after each delayed arrival."""
    episodes, length = actions.shape
    arms = int(arms or (actions.max() + 1))
    alpha = np.ones((episodes, arms), dtype=np.float64)
    beta = np.ones((episodes, arms), dtype=np.float64)
    prediction = np.full((episodes, length), 0.5, dtype=np.float64)
    rows = np.arange(episodes)
    for step in range(length):
        if step >= delay:
            source = step - delay
            arm = actions[:, source]
            outcome = rewards[:, source]
            alpha[rows, arm] += outcome
            beta[rows, arm] += 1.0 - outcome
        arm = actions[:, step]
        prediction[:, step] = alpha[rows, arm] / (alpha[rows, arm] + beta[rows, arm])
    return prediction


def generate(episodes: int, seed: int, cfg: dict, *, length: int | None = None,
             with_oracle: bool = True) -> dict:
    task = cfg["task"]
    arms, delay = int(task["arms"]), int(task["delay"])
    length = int(length or task["sequence_length"])
    rng = np.random.default_rng(seed)
    means = rng.random((episodes, arms))
    actions = rng.integers(0, arms, size=(episodes, length))
    rewards = (rng.random((episodes, length))
               < np.take_along_axis(means, actions, axis=1)).astype(np.float64)

    tokens = np.zeros((episodes, length, 2 * arms + 2), dtype=np.float32)
    rows, steps = np.arange(episodes)[:, None], np.arange(length)[None, :]
    tokens[rows, steps, actions] = 1.0
    arrived = steps >= delay
    source_steps = np.where(arrived, steps - delay, 0)
    source_rewards = np.take_along_axis(rewards, source_steps, axis=1)
    tokens[:, :, 2 * arms] = np.where(
        arrived, 2.0 * source_rewards - 1.0, 0.0).astype(np.float32)
    tokens[:, :, 2 * arms + 1] = arrived.astype(np.float32)
    # The second arm-sized span stays zero: the source arm must be routed.
    return {
        "tokens": tokens,
        "targets": rewards.astype(np.float32),
        "actions": actions,
        "rewards": rewards,
        "oracle": exact_beta_filter(actions, rewards, delay, arms) if with_oracle else None,
        "scored_mask": np.arange(length) >= delay,
    }


def bernoulli_kl(p: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12)
    q = np.clip(np.asarray(q, np.float64), 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def capability_score(bank: dict, logits: np.ndarray) -> float:
    with np.errstate(over="ignore"):
        probabilities = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    mask = bank["scored_mask"]
    oracle = bank["oracle"][:, mask]
    excess = bernoulli_kl(oracle, probabilities[:, mask]).sum()
    baseline = bernoulli_kl(oracle, 0.5).sum()
    return float(1.0 - excess / baseline)


def evaluate(model: torch.nn.Module, bank: dict, device: torch.device,
             chunk: int, *, strict: bool = False, episode_vectors: bool = False):
    outputs = []
    was_training = model.training
    model.eval()
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for start in range(0, len(bank["tokens"]), chunk):
            tokens = torch.from_numpy(bank["tokens"][start:start + chunk]).to(
                device=device, dtype=dtype)
            outputs.append(model(tokens).detach().cpu().numpy())
    model.train(was_training)
    logits = np.concatenate(outputs)
    if not np.isfinite(logits).all():
        # The original Transformer runs retried evaluation (not training) in float64.
        if not strict and isinstance(model, TransformerBlockModel) and dtype == torch.float32:
            return evaluate(copy.deepcopy(model).double(), bank, device, max(1, chunk // 2))
        raise FloatingPointError("nonfinite validation logits")
    score = capability_score(bank, logits)
    if not math.isfinite(score):
        raise FloatingPointError("nonfinite validation score")
    if episode_vectors:
        with np.errstate(over="ignore"):
            probabilities = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        oracle = bank["oracle"][:, bank["scored_mask"]]
        excess = bernoulli_kl(oracle, probabilities[:, bank["scored_mask"]]).sum(axis=1)
        baseline = bernoulli_kl(oracle, 0.5).sum(axis=1)
        return {"score": score, "excess_kl_by_episode": excess.tolist(),
                "baseline_kl_by_episode": baseline.tolist()}
    return score


# ---------------------------------------------------------------------------
# All measured trajectories and model starts (plotting may display subsets).


def experiment_grid(cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    rows = []
    transformer = cfg["transformer"]
    for raw_depth, grid in transformer["grids"].items():
        depth = int(raw_depth)
        for width in grid["Hd"]:
            heads = 1 if width < 32 else width // 32
            for run_index, run in enumerate(transformer["runs"]):
                for rate_index, rate in enumerate(
                        transformer["learning_rates_by_Hd"][str(width)]):
                    rows.append({
                        "index": len(rows), "family": "transformer",
                        "depth": depth, "Hd": width, "L": transformer["parent_context"],
                        "heads": heads, "head_dimension": width // heads,
                        "run": run_index, **run,
                        "rate_index": rate_index, "learning_rate": rate,
                    })
    mamba = cfg["mamba2"]
    for depth in mamba["depths"]:
        for width in mamba["Hd"]:
            for d_conv in mamba["d_conv"]:
                for run_index, run in enumerate(mamba["runs"]):
                    for rate_index, rate in enumerate(mamba["learning_rates"]):
                        rows.append({
                            "index": len(rows), "family": "mamba2",
                            "depth": depth, "Hd": width,
                            "d_state": width // mamba["d_inner"],
                            "d_conv": d_conv, "run": run_index, **run,
                            "rate_index": rate_index, "learning_rate": rate,
                        })
    return rows


def build_transformer(row: dict, cfg: dict, device: torch.device,
                      *, initialize: bool = True) -> torch.nn.Module:
    random.seed(row["initialization"])
    np.random.seed(row["initialization"])
    torch.manual_seed(row["initialization"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(row["initialization"])
    # The frozen parent was built on CPU at native L256 before replacing attention.
    # Child templates skip the fitted hint and inherit every trained tensor.
    model = TransformerBlockModel(
        d_model=row["Hd"], n_heads=row["heads"], L=row["L"],
        d_hidden=4 * row["Hd"], n_layers=row["depth"],
        d_in=cfg["task"]["input_dimension"], d_out=1,
    )
    replace_attention(model, **cfg["transformer"]["rope"])
    model.initialization_stats = (initialize_lag_head(model, cfg) if initialize
                                  else {"hint_applied": False, "reason": "inherited parent"})
    return model.to(device)


def _causal_identity(weight: torch.Tensor) -> torch.Tensor:
    value = torch.zeros_like(weight)
    value[:, 0, -1] = 1.0
    return value


def build_mamba2(row: dict, cfg: dict, device: torch.device) -> torch.nn.Module:
    spec = cfg["mamba2"]

    def construct(d_conv: int) -> Mamba2RegressionModel:
        return Mamba2RegressionModel(
            d_model=spec["d_model"], d_state=row["d_state"],
            n_layers=row["depth"], expand=spec["expand"],
            headdim=spec["head_dimension"], ngroups=spec["groups"],
            d_conv=d_conv, chunk_size=spec["chunk_size"],
            d_in=cfg["task"]["input_dimension"], d_out=1,
        )

    torch.manual_seed(row["initialization"])
    canonical_model = construct(spec["canonical_initialization_d_conv"])
    canonical = {name: value.detach().cpu().clone()
                 for name, value in canonical_model.state_dict().items()}
    del canonical_model
    torch.manual_seed(row["initialization"])
    model = construct(row["d_conv"])
    state = {}
    for name, template in model.state_dict().items():
        if name.endswith("conv1d.weight"):
            state[name] = _causal_identity(template)
        elif name.endswith("conv1d.bias"):
            state[name] = torch.zeros_like(template)
        else:
            state[name] = canonical[name].clone()
    model.load_state_dict(state, strict=True)
    return model.to(device)


def build_model(row: dict, cfg: dict, device: torch.device) -> torch.nn.Module:
    return (build_transformer(row, cfg, device) if row["family"] == "transformer"
            else build_mamba2(row, cfg, device))


def check_start(row: dict, model: torch.nn.Module, cfg: dict) -> None:
    if row["family"] == "transformer":
        if any(hasattr(block.attn, "p") for block in model.blocks):
            raise RuntimeError("RoPE must not retain learned relative-position biases")
        if not model.initialization_stats["hint_applied"]:
            raise RuntimeError("Missing native-L256 lag initialization")
        return
    for layer in model.layers:
        weight, bias = layer.conv1d.weight.detach(), layer.conv1d.bias.detach()
        if not torch.equal(weight[:, 0, -1], torch.ones_like(weight[:, 0, -1])) \
                or torch.count_nonzero(weight[:, :, :-1]) \
                or torch.count_nonzero(bias):
            raise RuntimeError("causal-identity convolution initialization differs")


def validation_banks(row: dict, cfg: dict) -> tuple[dict, dict]:
    prefix = "transformer" if row["family"] == "transformer" else "mamba"
    selection = cfg["task"][f"{prefix}_selection_bank"]
    audit = cfg["task"][f"{prefix}_audit_bank"]
    return (generate(selection["episodes"], selection["seed"], cfg),
            generate(audit["episodes"], audit["seed"], cfg))


def physical_batch(row: dict, cfg: dict) -> int:
    if row["family"] == "transformer" and row["Hd"] == 512 and row["L"] == 256:
        return 8
    return cfg["task"]["training_batch_size"]


def evaluation_chunk(row: dict) -> int:
    return (max(1, min(32, 4096 // row["L"]))
            if row["family"] == "transformer" else 64)


def train(index: int, output: Path, device_name: str, overwrite: bool = False) -> dict:
    cfg = load_config()
    rows = experiment_grid(cfg)
    if not 0 <= index < len(rows):
        raise ValueError(f"index must be in 0..{len(rows) - 1}")
    row = rows[index]
    if row["family"] == "transformer":
        if overwrite:
            raise ValueError("RoPE continuation evidence is never overwritten; use a new output folder")
        return train_transformer_group(row, cfg, output, device_name)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"trajectory_{index:04d}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build_model(row, cfg, device)
    check_start(row, model, cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=row["learning_rate"], betas=(0.9, 0.999),
        eps=1e-8, weight_decay=0.01, foreach=False, fused=False,
    )
    selection_bank, audit_bank = validation_banks(row, cfg)
    training = cfg["training"]
    batch_size = cfg["task"]["training_batch_size"]
    microbatch = physical_batch(row, cfg)
    curves = {"selection": {}, "audit": {}}
    status, completed = "FINITE", 0

    try:
        for step in range(1, training["steps"] + 1):
            batch = generate(batch_size, row["stream_base"] + step, cfg)
            scored = torch.from_numpy(batch["scored_mask"]).to(device)
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, batch_size, microbatch):
                end = min(begin + microbatch, batch_size)
                tokens = torch.from_numpy(batch["tokens"][begin:end]).to(device)
                targets = torch.from_numpy(batch["targets"][begin:end]).to(device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(tokens).float(), targets, reduction="none")[:, scored].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at update {step}")
                (loss * ((end - begin) / batch_size)).backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), training["gradient_clip"])
            if not torch.isfinite(gradient):
                raise FloatingPointError(f"nonfinite gradient at update {step}")
            optimizer.step()
            if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise FloatingPointError(f"nonfinite parameters at update {step}")
            completed = step
            if step in training["checkpoints"]:
                chunk = evaluation_chunk(row)
                curves["selection"][str(step)] = evaluate(model, selection_bank, device, chunk)
                curves["audit"][str(step)] = evaluate(model, audit_bank, device, chunk)
    except FloatingPointError:
        status = "DIVERGED"

    result = {
        "status": status,
        "row": row,
        "completed_updates": completed,
        "checkpoint_scores": curves,
        "effective_batch": batch_size,
        "physical_batch": microbatch,
    }
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda":
        if not state["torch_cuda"]:
            raise ValueError("CUDA continuation requires the parent's CUDA RNG states")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def require_finite(value) -> None:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError("nonfinite model or optimizer state")
    elif isinstance(value, dict):
        for child in value.values():
            require_finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            require_finite(child)


def transformer_update(model, optimizer, row, cfg, step) -> float:
    """One original float32 update, including width-dependent microbatching."""
    device = next(model.parameters()).device
    batch_size = cfg["task"]["training_batch_size"]
    batch = generate(batch_size, row["stream_base"] + step, cfg, with_oracle=False)
    scored = torch.from_numpy(batch["scored_mask"]).to(device)
    microbatch = physical_batch(row, cfg)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for begin in range(0, batch_size, microbatch):
        end = min(begin + microbatch, batch_size)
        tokens = torch.from_numpy(batch["tokens"][begin:end]).to(device)
        targets = torch.from_numpy(batch["targets"][begin:end]).to(device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(tokens).float(), targets, reduction="none")[:, scored].mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"nonfinite loss at update {step}")
        weight = (end - begin) / batch_size
        (loss * weight).backward()
        total_loss += float(loss.detach().cpu()) * weight
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
    if not bool(torch.isfinite(gradient)):
        raise FloatingPointError(f"nonfinite gradient at update {step}")
    optimizer.step()
    return total_loss


def transformer_branch(row, cfg, destination, device, selection_bank, parent=None):
    """Train a fixed parent or child; checkpoint selection is never performed."""
    spec = cfg["transformer"]
    start = spec["parent_step"] if parent is not None else 0
    end = spec["final_step"] if parent is not None else spec["parent_step"]
    destination.mkdir(exist_ok=False)
    record = {"row": row, "status": "running", "global_step": start,
              "validation": {}, "checkpoints": [], "parent_checkpoint": None,
              "inherited_optimizer_updates": start, "new_optimizer_updates": 0}
    try:
        model = build_transformer(row, cfg, device, initialize=parent is None)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=row["learning_rate"], betas=(0.9, 0.999),
            eps=1e-8, weight_decay=0.01, foreach=False, fused=False)
        record["initialization_stats"] = model.initialization_stats
        if parent is not None:
            state = torch.load(parent, map_location="cpu", weights_only=False)
            if state["global_step"] != start or state["row"] != {**row, "L": spec["parent_context"]}:
                raise ValueError("Wrong fixed-step parent checkpoint")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            restore_rng(state["rng"], device)
            record["parent_checkpoint"] = str(parent.relative_to(destination.parent))
            record["parent_initialization_stats"] = state["initialization_stats"]
            record["validation"][str(start)] = evaluate(
                model, selection_bank, device, evaluation_chunk(row), strict=True)
            del state
        for step in range(start + 1, end + 1):
            transformer_update(model, optimizer, row, cfg, step)
            record["global_step"] = step
            if step in spec["checkpoint_steps"]:
                record["validation"][str(step)] = evaluate(
                    model, selection_bank, device, evaluation_chunk(row), strict=True)
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "rng": rng_state(), "global_step": step, "row": row,
                         "config": cfg, "validation": dict(record["validation"]),
                         "initialization_stats": model.initialization_stats,
                         "parent_checkpoint": record["parent_checkpoint"]}
                require_finite(state["model"])
                require_finite(state["optimizer"])
                if any(float(moment["step"]) != step for moment in state["optimizer"]["state"].values()):
                    raise ValueError("Adam counters differ from global update")
                path = destination / f"step_{step:05d}.pt"
                with path.open("xb") as stream:
                    torch.save(state, stream)
                record["checkpoints"].append(path.name)
                (destination / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                print(json.dumps({"index": row["index"], "L": row["L"], "step": step,
                                  "validation": record["validation"][str(step)]}), flush=True)
        if parent is not None:
            fresh_spec = cfg["task"]["transformer_audit_bank"]
            fresh_bank = generate(fresh_spec["episodes"], fresh_spec["seed"], cfg)
            record["fresh_final"] = evaluate(model, fresh_bank, device, evaluation_chunk(row),
                                              strict=True, episode_vectors=True)
            record["fresh_final"].update(fresh_spec)
        record["status"] = "complete"
    except FloatingPointError as error:
        record.update(status="failed", error=str(error))
    except Exception as error:
        record.update(status="operational_failure", error=str(error))
        raise
    finally:
        record["new_optimizer_updates"] = record["global_step"] - start
        (destination / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def train_transformer_group(row, cfg, output, device_name):
    """Train one L256 parent once, then independently restore it for every L."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = cfg["transformer"]
    destination = output / f"transformer_{row['index']:04d}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)  # No automatic overwrite, restart, or retry.
    report = {"row": row, "config": cfg, "status": "running", "branches": {}}
    try:
        bank_spec = cfg["task"]["transformer_selection_bank"]
        selection_bank = generate(bank_spec["episodes"], bank_spec["seed"], cfg)
        parent_dir = destination / "parent256"
        parent = transformer_branch(row, cfg, parent_dir, device, selection_bank)
        report["branches"]["parent256"] = parent["status"]
        for context in spec["context_lengths"]:
            branch = f"warm{context}"
            child_row = {**row, "L": context}
            if parent["status"] == "failed":
                child = {"row": child_row, "status": "blocked_parent", "global_step": 0,
                         "validation": {}, "checkpoints": [], "new_optimizer_updates": 0,
                         "inherited_optimizer_updates": 0}
                (destination / branch).mkdir()
                (destination / branch / "result.json").write_text(json.dumps(child, indent=2) + "\n")
            else:
                child = transformer_branch(
                    child_row, cfg, destination / branch, device, selection_bank,
                    parent_dir / f"step_{spec['parent_step']:05d}.pt")
            report["branches"][branch] = child["status"]
        report["status"] = ("complete" if all(value == "complete" for value in report["branches"].values())
                            else "complete_with_failures")
    except Exception as error:
        report.update(status="operational_failure", error=str(error))
        raise
    finally:
        (destination / "group.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def pixel_key(row: dict) -> tuple:
    if row["family"] == "transformer":
        return row["family"], row["depth"], row["Hd"], row["L"]
    return row["family"], row["depth"], row["Hd"], row["d_conv"]


def load_results(root: Path, rows: list[dict]) -> list[dict]:
    records = []
    for row in rows:
        if row["family"] == "transformer":
            cfg = load_config()
            folder = root / f"transformer_{row['index']:04d}"
            group = json.loads((folder / "group.json").read_text())
            if group["row"] != row or group["config"] != cfg or group["status"] not in {
                "complete", "complete_with_failures"
            }:
                raise ValueError(f"Incomplete or mismatched Transformer group: {folder}")
            for context in cfg["transformer"]["context_lengths"]:
                branch = f"warm{context}"
                path = folder / branch / "result.json"
                record = json.loads(path.read_text())
                if record["row"] != {**row, "L": context} or record["status"] not in {
                    "complete", "failed", "blocked_parent"
                } or group["branches"].get(branch) != record["status"]:
                    raise ValueError(f"Invalid Transformer branch: {path}")
                if record["status"] == "complete" and record["global_step"] != cfg["transformer"]["final_step"]:
                    raise ValueError(f"Missing final endpoint: {path}")
                records.append(record)
            continue
        path = root / f"trajectory_{row['index']:04d}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing result: {path}")
        record = json.loads(path.read_text())
        if record.get("row") != row or record.get("status") not in {
            "FINITE", "DIVERGED"
        }:
            raise ValueError(f"invalid result: {path}")
        records.append(record)
    return records


def best_candidate(records: list[dict], checkpoints: list[int]) -> dict:
    candidates = []
    expected_steps = {str(step) for step in checkpoints}
    for record in records:
        if record["status"] == "DIVERGED":
            continue
        curves = record["checkpoint_scores"]
        if set(curves.get("selection", {})) != expected_steps or set(
            curves.get("audit", {})
        ) != expected_steps:
            raise ValueError("a finite result is missing checkpoint scores")
        row = record["row"]
        for step in checkpoints:
            key = str(step)
            candidates.append({
                "selection": float(curves["selection"][key]),
                "paired_audit": float(curves["audit"][key]),
                "checkpoint": step,
                "run": row["run"],
                "learning_rate": row["learning_rate"],
                "trajectory_index": row["index"],
            })
    if not candidates:
        raise RuntimeError("every candidate diverged")
    return min(candidates, key=lambda item: (
        -item["selection"], item["checkpoint"], item["run"],
        item["learning_rate"], item["trajectory_index"],
    ))


def transformer_winner(records, final_step=12000):
    """Select only complete final validation endpoints, never their fresh scores."""
    eligible = [record for record in records if record["status"] == "complete"]
    if any(not math.isfinite(record["validation"][str(final_step)]) for record in eligible):
        raise ValueError("A complete endpoint lacks a finite final validation score")
    if not eligible:
        return None
    record = min(eligible, key=lambda item: (
        -item["validation"][str(final_step)], item["row"]["run"],
        item["row"]["learning_rate"], item["row"]["rate_index"], item["row"]["index"]))
    fresh = record["fresh_final"]
    excess = np.asarray(fresh["excess_kl_by_episode"], dtype=np.float64)
    denominator = np.asarray(fresh["baseline_kl_by_episode"], dtype=np.float64)
    if excess.shape != denominator.shape or excess.ndim != 1 or len(excess) < 2 \
            or not np.isfinite(excess).all() or not np.isfinite(denominator).all() \
            or not (denominator > 0).all():
        raise ValueError("Invalid fresh episode vectors")
    ratio = float(excess.sum() / denominator.sum())
    if not math.isclose(1 - ratio, fresh["score"], abs_tol=1e-12, rel_tol=0):
        raise ValueError("Fresh score does not reconstruct from episode vectors")
    se = float((excess - ratio * denominator).std(ddof=1) / np.sqrt(len(excess)) / denominator.mean())
    return {"selection": record["validation"][str(final_step)], "fresh": fresh["score"],
            "run": record["row"]["run"], "learning_rate": record["row"]["learning_rate"],
            "trajectory_index": record["row"]["index"], "checkpoint": final_step,
            "fresh_episode_standard_error": se,
            "fresh_episode_95_percent_ci": [fresh["score"] - 1.96 * se, fresh["score"] + 1.96 * se]}


def transformer_seed_summary(records, seeds, final_step=12000):
    winners = [transformer_winner([record for record in records if record["row"]["run"] == seed],
                                 final_step) for seed in range(seeds)]
    scores = [winner["fresh"] for winner in winners if winner is not None]
    all_present = len(scores) == seeds
    return {"per_seed": winners, "expected_count": seeds, "available_count": len(scores),
            "missing_seed_indices": [seed for seed, winner in enumerate(winners) if winner is None],
            "mean": float(np.mean(scores)) if all_present else None,
            "standard_deviation": float(np.std(scores, ddof=1)) if all_present and seeds > 1 else None,
            "range": [min(scores), max(scores)] if all_present else None,
            "available_only_mean": float(np.mean(scores)) if scores else None,
            "candidate_status_counts": {status: sum(record["status"] == status for record in records)
                                        for status in ("complete", "failed", "blocked_parent")}}


def value_matrix(winners: dict[tuple, dict], keys: list[list[tuple]],
                 field: str) -> list[list[float]]:
    return [[winners[key][field] if winners[key] is not None else None for key in row] for row in keys]


def summarize(input_root: Path, output: Path) -> dict:
    cfg = load_config()
    rows = experiment_grid(cfg)
    grouped = defaultdict(list)
    for record in load_results(input_root, rows):
        grouped[pixel_key(record["row"])].append(record)
    winners = {
        key: (transformer_winner(records, cfg["transformer"]["final_step"]) if key[0] == "transformer"
              else best_candidate(records, cfg["training"]["checkpoints"]))
        for key, records in grouped.items()
    }

    contexts = cfg["transformer"]["context_lengths"]
    transformer_panels = {}
    for depth, grid in cfg["transformer"]["grids"].items():
        widths = grid["Hd"]
        keys = [
            [("transformer", int(depth), width, context) for context in contexts]
            for width in widths
        ]
        transformer_panels[f"D{depth}"] = {
            "x": contexts,
            "y": widths,
            "selection": value_matrix(winners, keys, "selection"),
            "fresh": value_matrix(winners, keys, "fresh"),
            "display": "fresh",
            "seed_results": [[transformer_seed_summary(
                grouped[key], len(cfg["transformer"]["runs"]), cfg["transformer"]["final_step"])
                for key in row] for row in keys],
        }

    mamba = cfg["mamba2"]
    mamba_panels = {}
    for depth in mamba["depths"]:
        keys = [
            [("mamba2", depth, width, d_conv) for d_conv in mamba["d_conv"]]
            for width in mamba["Hd"]
        ]
        mamba_panels[f"D{depth}"] = {
            "x": mamba["d_conv"], "y": mamba["Hd"],
            "selection": value_matrix(winners, keys, "selection"),
            "paired_audit": value_matrix(winners, keys, "paired_audit"),
        }
    document = {
        "metric": {
            "name": cfg["metric"]["name"],
            "range": [0.0, 1.0],
            "higher_is_better": True,
            "default_display": cfg["selection"]["display"],
            "transformer_display": "fresh independent score at the final-validation-selected winner",
        },
        "transformer": {"x_label": "L", "panels": transformer_panels},
        "mamba2": {"x_label": "d_conv", "panels": mamba_panels},
        "protocol": {"transformer": cfg["transformer"], "task": cfg["task"],
                     "mamba_selection": cfg["selection"]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return document


def smoke() -> dict:
    cfg = load_config()
    rows = experiment_grid(cfg)
    sample = generate(2, 2027, cfg, length=32)
    arms = cfg["task"]["arms"]
    task_ok = (
        sample["tokens"].shape == (2, 32, cfg["task"]["input_dimension"])
        and not np.count_nonzero(sample["tokens"][:, :, arms:2 * arms])
        and np.array_equal(
            sample["oracle"], exact_beta_filter(
                sample["actions"], sample["rewards"], cfg["task"]["delay"], arms))
        and int(np.flatnonzero(sample["scored_mask"])[0]) == cfg["task"]["delay"]
    )
    device = torch.device("cpu")
    tokens = torch.from_numpy(sample["tokens"])
    representatives = [
        next(row for row in rows if row["family"] == "transformer"
             and row["depth"] == 2 and row["Hd"] == 2),
        next(row for row in rows if row["family"] == "transformer"
             and row["depth"] == 2 and row["Hd"] == 4),
        next(row for row in rows if row["family"] == "mamba2"
             and row["depth"] == 2 and row["Hd"] == 32 and row["d_conv"] == 17),
    ]
    finite = []
    for row in representatives:
        model = build_model(row, cfg, device)
        check_start(row, model, cfg)
        logits = model(tokens)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(sample["targets"]))
        loss.backward()
        finite.append(bool(torch.isfinite(logits).all() and torch.isfinite(loss)))

    row8 = next(row for row in rows if row["family"] == "mamba2"
                and row["Hd"] == 32 and row["d_conv"] == 8)
    row40 = {**row8, "d_conv": 40}
    with torch.no_grad():
        y8 = build_mamba2(row8, cfg, device)(tokens)
        y40 = build_mamba2(row40, cfg, device)(tokens)
    result = {
        "passed": bool(task_ok and all(finite) and torch.equal(y8, y40)),
        "job_count": len(rows),
        "transformer_parent_groups": 210,
        "transformer_target_trajectories": 2520,
        "mamba_trajectories": 1440,
        "pixel_count": 240,
        "task_oracle_exact": bool(task_ok),
        "model_paths_finite": finite,
        "mamba_delta_start_equal_across_convolution_widths": bool(torch.equal(y8, y40)),
    }
    if not result["passed"] or len(rows) != 1650:
        raise RuntimeError(f"smoke check failed: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the size of the experiment grid")
    commands.add_parser("smoke")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--index", type=int, required=True)
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "positional_routing")
    run_parser.add_argument("--overwrite", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument(
        "--input", type=Path, default=ROOT / "outputs" / "positional_routing"
    )
    summary.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "positional_routing" / "plot_data.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "list":
        rows = experiment_grid()
        families = {name: sum(row["family"] == name for row in rows)
                    for name in ("transformer", "mamba2")}
        print(json.dumps({"jobs": len(rows), "by_family": families,
                          "transformer_job": "One L256 parent plus all 12 target continuations",
                          "transformer_target_trajectories": families["transformer"] * 12,
                          "mamba_job": "One unchanged-protocol trajectory"}, indent=2))
    elif args.command == "smoke":
        print(json.dumps(smoke(), indent=2))
    elif args.command == "run":
        print(json.dumps(train(args.index, args.output, args.device, args.overwrite), indent=2))
    else:
        result = summarize(args.input, args.output)
        print(json.dumps({
            "transformer_panels": list(result["transformer"]["panels"]),
            "mamba_panels": list(result["mamba2"]["panels"]),
        }, indent=2))


if __name__ == "__main__":
    main()
