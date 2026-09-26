"""Train the content-routing sweeps and rebuild their plot data."""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]


STUDIES = ("transformer_mechanisms", "mamba_mechanisms", "resource_scaling")
_CODEBOOKS: dict[tuple[int, int, int], np.ndarray] = {}


def load_config() -> dict:
    return json.loads((HERE / "config.json").read_text())


# ---------------------------------------------------------------------------
# Task and metric


def build_codebook(n_keys: int, width: int, seed: int) -> np.ndarray:
    """The fixed compressed codebook used in every displayed experiment."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n_keys, width))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for _ in range(20_000):
        gram = vectors @ vectors.T
        np.fill_diagonal(gram, 0.0)
        i, j = np.unravel_index(np.abs(gram).argmax(), gram.shape)
        step = 0.01 * np.sign(gram[i, j])
        vectors[i] -= step * vectors[j]
        vectors[j] -= step * vectors[i]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def codebook(r_key: int, cfg: dict) -> np.ndarray:
    width = int(cfg["task"]["key_dimensions"][str(r_key)])
    seed = int(cfg["task"]["codebook_seed"])
    key = (r_key, width, seed)
    if key not in _CODEBOOKS:
        _CODEBOOKS[key] = build_codebook(*key)
    return _CODEBOOKS[key]


def cyclic_keys(rng: np.random.Generator, n: int, r_key: int, length: int) -> np.ndarray:
    cycles = (length + r_key - 1) // r_key
    return np.stack([
        np.concatenate([rng.permutation(r_key) for _ in range(cycles)])[:length]
        for _ in range(n)
    ])


def previous_occurrence(keys: np.ndarray, r_key: int) -> np.ndarray:
    n, length = keys.shape
    previous = np.full((n, length), -1, dtype=np.int64)
    last = np.full((n, r_key), -1, dtype=np.int64)
    rows = np.arange(n)
    for t in range(length):
        previous[:, t] = last[rows, keys[:, t]]
        last[rows, keys[:, t]] = t
    return previous


def staggered_spans(r_arms: int, r_key: int, cfg: dict) -> dict[str, tuple[int, int] | int]:
    dk = int(cfg["task"]["key_dimensions"][str(r_key)])
    i, spans = 0, {}
    for name, width in (("q_arm", r_arms), ("q_key", dk), ("sign", 1),
                        ("mask", 1), ("w_arm", r_arms), ("w_key", dk),
                        ("w_valid", 1)):
        spans[name] = (i, i + width)
        i += width
    spans["total"] = i
    return spans


def _bandit_history(n: int, seed: int, r_arms: int, r_key: int,
                    length: int) -> dict:
    rng = np.random.default_rng(seed)
    means = rng.random((n, r_arms))
    actions = rng.integers(0, r_arms, size=(n, length))
    keys = cyclic_keys(rng, n, r_key, length)
    rewards = (rng.random((n, length))
               < np.take_along_axis(means, actions, axis=1)).astype(np.float64)
    rho = previous_occurrence(keys, r_key)
    arrived = rho >= 0
    source = np.where(arrived, rho, 0)
    source_arm = np.take_along_axis(actions, source, axis=1)
    source_reward = np.take_along_axis(rewards, source, axis=1)
    return {"mu": means, "actions": actions, "keys": keys, "rho": rho,
            "y": rewards, "arrived": arrived, "src_arm": source_arm,
            "src_y": source_reward, "R_arms": r_arms, "R_key": r_key,
            "T": length}


def generate_staggered(n: int, seed: int, r_arms: int, r_key: int,
                       length: int, cfg: dict) -> dict:
    """Query the current key while writing the preceding action/key pair."""
    data = _bandit_history(n, seed, r_arms, r_key, length)
    spans = staggered_spans(r_arms, r_key, cfg)
    rows, steps = np.arange(n)[:, None], np.arange(length)[None, :]
    tokens = np.zeros((n, length, spans["total"]), dtype=np.float32)
    tokens[rows, steps, spans["q_arm"][0] + data["actions"]] = 1.0
    tokens[:, :, spans["q_key"][0]:spans["q_key"][1]] = codebook(r_key, cfg)[data["keys"]]
    tokens[:, :, spans["sign"][0]] = np.where(
        data["arrived"], 2.0 * data["src_y"] - 1.0, 0.0)
    tokens[:, :, spans["mask"][0]] = data["arrived"].astype(np.float32)
    tokens[rows[:, :1], steps[:, 1:],
           spans["w_arm"][0] + data["actions"][:, :-1]] = 1.0
    tokens[:, 1:, spans["w_key"][0]:spans["w_key"][1]] = codebook(r_key, cfg)[
        data["keys"][:, :-1]]
    tokens[:, 1:, spans["w_valid"][0]] = 1.0
    return {**data, "tokens": tokens, "targets": data["y"].astype(np.float32)}


def exact_beta_filter(data: dict) -> np.ndarray:
    n, length = data["actions"].shape
    r_arms = data["R_arms"]
    alpha = np.ones((n, r_arms))
    beta = np.ones((n, r_arms))
    rows = np.arange(n)
    probability = np.empty((n, length), dtype=np.float64)
    for t in range(length):
        mask = data["arrived"][:, t]
        if mask.any():
            arm = data["src_arm"][:, t]
            outcome = data["src_y"][:, t]
            alpha[rows[mask], arm[mask]] += outcome[mask]
            beta[rows[mask], arm[mask]] += 1.0 - outcome[mask]
        current = data["actions"][:, t]
        probability[:, t] = alpha[rows, current] / (alpha[rows, current] + beta[rows, current])
    return probability


def bernoulli_kl(p: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12)
    q = np.clip(np.asarray(q, np.float64), 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def capability_score(oracle: np.ndarray, logits: np.ndarray, mask: np.ndarray) -> float:
    with np.errstate(over="ignore"):
        prediction = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    excess = (bernoulli_kl(oracle, prediction) * mask).sum(axis=1)
    baseline = (bernoulli_kl(oracle, 0.5) * mask).sum(axis=1)
    return float(1.0 - excess.sum() / baseline.sum())


# ---------------------------------------------------------------------------
# Models


from belief_routing.models.practical.content_routing import (
    mamba_model, transformer_mechanism_model,
)


# ---------------------------------------------------------------------------
# Experiment grid and training


def experiment_grid(study: str, cfg: dict) -> list[dict]:
    rows = []
    if study == "transformer_mechanisms":
        spec = cfg["mechanism_heatmaps"]["transformer"]
        training = cfg["transformer_training"]
        # One indexed group shares a parent across all target contexts.
        for mechanism in spec["mechanisms"]:
            for Hd in spec["Hd"]:
                for seed, pair in enumerate(training["paired_seeds"]):
                    for lr in training["learning_rates"]:
                        rows.append({"L": training["parent_context"], "Hd": Hd,
                                     "mechanism": mechanism, "seed": seed,
                                     "lr": lr, **pair})
    elif study == "mamba_mechanisms":
        spec = cfg["mechanism_heatmaps"]["mamba2"]
        for Hd in spec["Hd"]:
            for d_conv in spec["d_conv"]:
                for pair in spec["paired_seeds"]:
                    for mechanism in spec["mechanisms"]:
                        for lr in spec["learning_rates"]:
                            rows.append({"Hd": Hd, "d_conv": d_conv,
                                         "mechanism": mechanism, "lr": lr, **pair})
    elif study == "resource_scaling":
        spec = cfg["resource_scaling"]
        for r_index, R in enumerate(spec["candidate_keys"]):
            for family in ("transformer", "mamba2"):
                widths = list(spec[family]["Hd"])
                if family == "mamba2" and R in (8, 16):
                    widths = spec[family]["small_inner_Hd"] + widths
                for Hd in widths:
                    if family == "transformer":
                        training = cfg["transformer_training"]
                        for seed, pair in enumerate(training["paired_seeds"]):
                            for lr in training["learning_rates"]:
                                rows.append({"family": family, "R": R, "Hd": Hd,
                                             "L": spec["transformer"]["context_length"],
                                             "seed": seed, "lr": lr,
                                             "mechanism": "softmax", **pair})
                        continue
                    for seed in range(spec["seeds"]):
                        for lr in spec["learning_rates"]:
                            rows.append({"family": family, "R": R, "Hd": Hd,
                                         "seed": seed, "lr": lr,
                                         "mechanism": "full",
                                         "d_conv": 1,
                                         "initialization": spec["initialization_seed_base"] + seed,
                                         "stream_base": spec["training_seed_base"]
                                         + 1_000_000 * r_index + 100_000 * seed})
    else:
        raise ValueError(study)
    return rows


def device_from_name(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def configure_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def _task_for_cell(study: str, cell: dict, n: int, seed: int,
                   cfg: dict) -> dict:
    r_arms = int(cfg["task"]["arms"])
    length = int(cfg["task"]["sequence_length"])
    if study == "resource_scaling":
        return generate_staggered(n, seed, r_arms, cell["R"], length, cfg)
    spec = cfg["mechanism_heatmaps"][
        "transformer" if study == "transformer_mechanisms" else "mamba2"]
    return generate_staggered(n, seed, r_arms, int(spec["candidate_keys"]),
                              length, cfg)


def _model_for_cell(study: str, cell: dict, d_in: int, cfg: dict,
                    device: torch.device) -> nn.Module:
    if study == "transformer_mechanisms":
        return transformer_mechanism_model(cell, d_in, cfg, device)
    if study == "mamba_mechanisms":
        return mamba_model(cell, d_in, cfg,
                           cfg["mechanism_heatmaps"]["mamba2"], device)
    spec = cfg["resource_scaling"]
    if cell["family"] == "transformer":
        return transformer_mechanism_model(cell, d_in, cfg, device)
    torch.manual_seed(cell["initialization"])
    return mamba_model(cell, d_in, cfg, spec["mamba2"], device)


def _evaluate(model: nn.Module, device: torch.device, bank: dict,
              oracle: np.ndarray, chunk: int) -> float:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(bank["tokens"]), chunk):
            tokens = torch.from_numpy(bank["tokens"][start:start + chunk]).to(device)
            outputs.append(model(tokens).float().cpu().numpy())
    model.train()
    logits = np.concatenate(outputs, axis=0)[..., 0]
    return capability_score(oracle, logits, bank["arrived"])


def train(study: str, index: int, cell: dict, cfg: dict, device: torch.device,
          directory: pathlib.Path) -> dict:
    """Train Mamba with BCE and its 1,000-update source-arm objective."""
    if study == "transformer_mechanisms" or cell.get("family") == "transformer":
        raise ValueError("RoPE Transformers use train_transformer_group")
    configure_float32()
    directory.mkdir(parents=True, exist_ok=False)
    shared = cfg["shared_training"]
    if study == "resource_scaling":
        spec = cfg["resource_scaling"]
        R = cell["R"]
    else:
        spec = cfg["mechanism_heatmaps"]["mamba2"]
        R = spec["candidate_keys"]
    bank_seed = cfg["validation_seeds"][str(R)]
    train_seed = lambda step: int(cell["stream_base"]) + step
    eval_chunk = 16
    steps, checkpoints = int(spec["steps"]), spec["checkpoints"]

    bank = _task_for_cell(
        study, cell, int(shared["validation_episodes"]), bank_seed, cfg)
    oracle = exact_beta_filter(bank)
    model = _model_for_cell(study, cell, bank["tokens"].shape[-1], cfg, device)
    options = dict(cfg["mamba_optimizer"])
    options["betas"] = tuple(options["betas"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cell["lr"], **options)

    validation, divergence = {}, None
    for step in range(1, steps + 1):
        batch = _task_for_cell(
            study, cell, int(shared["batch_size"]), train_seed(step), cfg)
        tokens = torch.from_numpy(batch["tokens"]).to(device)
        targets = torch.from_numpy(batch["targets"]).to(device)
        arrived = torch.from_numpy(batch["arrived"]).to(device)
        source_arm = torch.from_numpy(batch["src_arm"].astype(np.int64)).to(device)
        output = model(tokens).float()
        loss = F.binary_cross_entropy_with_logits(output[..., 0][arrived],
                                                  targets[arrived])
        if step <= int(shared["source_arm_auxiliary_loss_until"]):
            loss = loss + float(shared["source_arm_auxiliary_weight"]) * F.cross_entropy(
                output[..., 1:1 + cfg["task"]["arms"]][arrived], source_arm[arrived])
        if not bool(torch.isfinite(loss)):
            divergence = {"kind": "nonfinite loss", "step": step}
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(shared["gradient_clip"]))
        if not bool(torch.isfinite(grad_norm)):
            divergence = {"kind": "nonfinite gradient", "step": step}
            break
        optimizer.step()
        if step in checkpoints:
            score = _evaluate(model, device, bank, oracle, eval_chunk)
            if not math.isfinite(score):
                divergence = {"kind": "nonfinite validation", "step": step}
                break
            validation[str(step)] = score
            torch.save({"model": portable(model.state_dict()), "step": step},
                       directory / f"step_{step:05d}.pt")

    complete = divergence is None and len(validation) == len(checkpoints)
    # Select from finite scheduled checkpoints, including those before divergence.
    score = max(validation.values()) if validation else None
    return {
        "study": study, "index": index, "cell": cell,
        "status": "finite" if complete else "diverged",
        "divergence": divergence, "steps": steps,
        "validation": validation, "score": score,
    }


# RoPE follows one fixed schedule for every candidate: 6k updates at L256,
# then exact Adam/RNG continuation for 6k updates at each target L.


def portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: portable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(portable(child) for child in value)
    return value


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


def training_state(model, optimizer, step: int) -> dict:
    require_finite(model.state_dict())
    require_finite(optimizer.state_dict())
    moments = optimizer.state_dict()["state"]
    if (len(moments) != len(list(model.parameters()))
            or any(float(state["step"]) != step for state in moments.values())):
        raise ValueError("Adam counters do not match the global update")
    return {
        "model": portable(model.state_dict()),
        "optimizer": portable(optimizer.state_dict()), "global_step": step,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else []},
    }


def restore_training_state(model, optimizer, state: dict, device: torch.device) -> None:
    """Restore all training state, leaving the target's attention window intact."""
    require_finite(state["model"])
    require_finite(state["optimizer"])
    model.load_state_dict(state["model"], strict=True)
    # load_state_dict may share CPU tensors: copy so one child cannot mutate
    # its siblings' parent Adam moments.
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if device.type == "cuda":
        if not rng["torch_cuda"]:
            raise ValueError("CUDA continuation needs the saved CUDA RNG")
        torch.cuda.set_rng_state_all([value.cpu() for value in rng["torch_cuda"]])


def transformer_optimizer(model: nn.Module, cell: dict, cfg: dict):
    options = dict(cfg["transformer_training"]["optimizer"])
    options["betas"] = tuple(options["betas"])
    return torch.optim.AdamW(model.parameters(), lr=cell["lr"], **options)


def transformer_bank_spec(cell: dict, cfg: dict) -> dict:
    R = cell.get("R", cfg["mechanism_heatmaps"]["transformer"]["candidate_keys"])
    return {"seed": cfg["validation_seeds"][str(R)],
            "episodes": cfg["shared_training"]["validation_episodes"]}


def evaluate_transformer(model, bank: dict, oracle: np.ndarray,
                         device: torch.device) -> dict:
    was_training, outputs = model.training, []
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(bank["tokens"]), 16):
                tokens = torch.from_numpy(bank["tokens"][start:start + 16]).to(device)
                outputs.append(model(tokens).cpu().numpy())
    finally:
        model.train(was_training)
    logits = np.concatenate(outputs, axis=0)
    if not np.isfinite(logits).all():
        raise FloatingPointError("nonfinite evaluation logits")
    with np.errstate(over="ignore"):
        prediction = 1.0 / (1.0 + np.exp(-logits[..., 0].astype(np.float64)))
    excess = (bernoulli_kl(oracle, prediction) * bank["arrived"]).sum(axis=1)
    denominator = (bernoulli_kl(oracle, 0.5) * bank["arrived"]).sum(axis=1)
    if (not np.isfinite(excess).all() or not np.isfinite(denominator).all()
            or denominator.sum() <= 0):
        raise FloatingPointError("invalid evaluation KL sums")
    result = {"score": capability_score(oracle, logits[..., 0], bank["arrived"]),
              "episodes": len(excess), "excess_kl_sum": float(excess.sum()),
              "baseline_kl_sum": float(denominator.sum())}
    return result


def _transformer_update(model, optimizer, batch: dict, step: int, cfg: dict) -> None:
    device = next(model.parameters()).device
    shared = cfg["shared_training"]
    tokens = torch.from_numpy(batch["tokens"]).to(device)
    targets = torch.from_numpy(batch["targets"]).to(device)
    arrived = torch.from_numpy(batch["arrived"]).to(device)
    source_arm = torch.from_numpy(batch["src_arm"].astype(np.int64)).to(device)
    optimizer.zero_grad(set_to_none=True)
    output = model(tokens).float()
    loss = F.binary_cross_entropy_with_logits(output[..., 0][arrived], targets[arrived])
    if step <= int(shared["source_arm_auxiliary_loss_until"]):
        loss = loss + float(shared["source_arm_auxiliary_weight"]) * F.cross_entropy(
            output[..., 1:1 + cfg["task"]["arms"]][arrived], source_arm[arrived])
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(shared["gradient_clip"]))
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("nonfinite gradient norm")
    optimizer.step()


def train_transformer_group(study: str, index: int, cell: dict, cfg: dict,
                             device: torch.device, directory: pathlib.Path) -> dict:
    """Train one shared parent and its context continuations."""
    configure_float32()
    directory.mkdir(parents=True, exist_ok=False)
    training = cfg["transformer_training"]
    parent_step, final_step = training["parent_step"], training["steps"]
    parent_context = training["parent_context"]
    contexts = (cfg["mechanism_heatmaps"]["transformer"]["context_lengths"]
                if study == "transformer_mechanisms" else [cell["L"]])
    selection_spec = transformer_bank_spec(cell, cfg)
    bank = _task_for_cell(study, cell, selection_spec["episodes"],
                          selection_spec["seed"], cfg)
    oracle = exact_beta_filter(bank)

    def branch(context, start, end, parent=None):
        name = "parent256" if parent is None else f"warm{context}"
        destination = directory / name
        destination.mkdir()
        record = {"cell": dict(cell, L=context), "status": "running", "branch": name,
                  "global_step": start, "validation": {}, "score": None,
                  "selection_bank": selection_spec, "checkpoints": [],
                  "inherited_optimizer_updates": start}
        model = _model_for_cell(study, dict(cell, L=context), bank["tokens"].shape[-1],
                                 cfg, device)
        optimizer = transformer_optimizer(model, cell, cfg)
        if parent is not None:
            restore_training_state(model, optimizer, parent, device)
            record["parent_checkpoint"] = f"parent256/step_{parent_step:05d}.pt"
        try:
            if parent is not None:
                record["validation"][str(start)] = evaluate_transformer(
                    model, bank, oracle, device)["score"]
            for step in range(start + 1, end + 1):
                record["attempted_step"] = step
                batch = _task_for_cell(study, cell, cfg["shared_training"]["batch_size"],
                                       cell["stream_base"] + step, cfg)
                _transformer_update(model, optimizer, batch, step, cfg)
                record["global_step"] = step
                if step in training["checkpoints"]:
                    record["validation"][str(step)] = evaluate_transformer(
                        model, bank, oracle, device)["score"]
                    state = training_state(model, optimizer, step)
                    state.update(cell=cell, context=context, config=cfg, branch=name)
                    filename = f"step_{step:05d}.pt"
                    torch.save(state, destination / filename)
                    record["checkpoints"].append(filename)
                    (destination / "result.json").write_text(
                        json.dumps(record, indent=2, allow_nan=False) + "\n")
            if parent is not None:
                record["score"] = record["validation"][str(final_step)]
            record["status"] = "complete"
        except FloatingPointError as error:
            record.update(status="failed", failure=str(error), score=None)
        except Exception as error:
            record.update(status="operational_failure", failure=repr(error))
            raise
        finally:
            (destination / "result.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n")
        return record

    parent_record = branch(parent_context, 0, parent_step)
    children = []
    if parent_record["status"] == "complete":
        parent = torch.load(directory / "parent256" / f"step_{parent_step:05d}.pt",
                            map_location="cpu", weights_only=False)
        for context in contexts:
            children.append(branch(context, parent_step, final_step, parent))
    else:
        children = [{"cell": dict(cell, L=context), "status": "blocked_parent",
                     "score": None, "validation": {}, "global_step": 0}
                    for context in contexts]
    return {"study": study, "index": index, "cell": cell,
            "parent": parent_record, "children": children,
            "config": cfg, "torch_version": str(torch.__version__)}


def result_path(root: pathlib.Path, study: str, index: int) -> pathlib.Path:
    return root / study / f"cell_{index:05d}.json"



def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_one(study, index, output, device):
    cfg = load_config()
    cell = experiment_grid(study, cfg)[index]
    if (output / "selections.json").exists():
        raise RuntimeError("Selection is complete; use a new training directory.")
    destination = result_path(output, study, index)
    if destination.exists():
        raise FileExistsError(destination)
    if study == "transformer_mechanisms" or cell.get("family") == "transformer":
        result = train_transformer_group(study, index, cell, cfg, device,
                                         destination.with_suffix(""))
    else:
        result = train(study, index, cell, cfg, device, destination.with_suffix(""))
    write(destination, result)


def cell_key(study, cell):
    if study == "resource_scaling":
        return [cell["family"], cell["R"], cell["Hd"]]
    family = "transformer" if study == "transformer_mechanisms" else "mamba2"
    return [family, cell["mechanism"], cell["Hd"],
            cell["L"] if family == "transformer" else cell["d_conv"]]


def choose(records, transformer, final_step):
    candidates = []
    for record in records:
        if record["status"] not in ("finite", "complete", "diverged", "failed", "blocked_parent"):
            raise ValueError("Missing or nonterminal training result")
        if transformer and record["status"] != "complete":
            continue
        for step, score in record["validation"].items():
            if transformer and int(step) != final_step:
                continue
            if not math.isfinite(score):
                raise ValueError("Invalid validation score")
            candidates.append((score, int(step), record))
    if not candidates:
        return None
    score, step, record = min(candidates, key=lambda value: (
        -value[0], value[2]["cell"]["initialization"], value[2]["cell"]["lr"], value[1]))
    return dict(validation=score, step=step, cell=record["cell"],
                checkpoint=str(pathlib.Path(record["directory"]) / f"step_{step:05d}.pt"))


def select(output):
    cfg = load_config()
    selections = dict(mechanisms=[], scaling=[], frontiers=[])
    for study in STUDIES:
        grouped = defaultdict(list)
        for index, cell in enumerate(experiment_grid(study, cfg)):
            source = result_path(output, study, index)
            record = read(source)
            if record["study"] != study or record["cell"] != cell:
                raise ValueError("Training result does not match the grid")
            is_transformer = study == "transformer_mechanisms" or cell.get("family") == "transformer"
            records = record["children"] if is_transformer else [record]
            for item in records:
                directory = source.with_suffix("").relative_to(output)
                if is_transformer:
                    directory = directory / f"warm{item['cell']['L']}"
                item = dict(item, directory=str(directory))
                grouped[tuple(cell_key(study, item["cell"]))].append(item)
        for key, records in grouped.items():
            transformer = key[0] == "transformer"
            winner = choose(records, transformer, cfg["transformer_training"]["steps"])
            row = dict(key=list(key), validation=None)
            if winner is not None:
                row.update(winner, seed=winner["cell"]["initialization"],
                           rate=winner["cell"]["lr"], study=study)
            selections["scaling" if study == "resource_scaling" else "mechanisms"].append(row)
    for family in ("transformer", "mamba2"):
        for R in cfg["resource_scaling"]["candidate_keys"]:
            passed = [r["key"][2] for r in selections["scaling"] if r["key"][:2] == [family, R]
                      and r["validation"] is not None and r["validation"] >= .8]
            selections["frontiers"].append(dict(family=family, R=R, Hd=min(passed) if passed else None))
    write(output / "config.json", cfg)
    write(output / "selections.json", selections)


def requested_cells(selections):
    rows = [("mechanisms", row) for row in selections["mechanisms"]]
    by_key = {tuple(row["key"]): row for row in selections["scaling"]}
    for frontier in selections["frontiers"]:
        if frontier["Hd"] is not None:
            key = (frontier["family"], frontier["R"], frontier["Hd"])
            rows.append(("scaling", by_key[key]))
    return rows


def test(output, device):
    configure_float32()
    cfg = read(output / "config.json")
    seeds = {(study, tuple(row["key"])): row["seed"]
             for study, rows in cfg["test_seeds"].items() for row in rows}
    selections = read(output / "selections.json")
    results = []
    with (output / "test_results.json").open("x") as stream:
        for study, row in requested_cells(selections):
            score = None
            if row["validation"] is not None:
                seed = seeds[study, tuple(row["key"])]
                bank = _task_for_cell(row["study"], row["cell"], cfg["test_episodes"], seed, cfg)
                model = _model_for_cell(row["study"], row["cell"], bank["tokens"].shape[-1], cfg, device)
                checkpoint = torch.load(output / row["checkpoint"], map_location="cpu", weights_only=False)
                model.load_state_dict(checkpoint["model"], strict=True)
                if row["key"][0] == "transformer":
                    score = evaluate_transformer(model, bank, exact_beta_filter(bank), device)["score"]
                else:
                    score = _evaluate(model, device, bank, exact_beta_filter(bank), 16)
            results.append(dict(study=study, key=row["key"], score=score))
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def summarize(directory, output):
    selections = read(directory / "selections.json")
    results = read(directory / "test_results.json")
    scores = {(row["study"], tuple(row["key"])): row["score"] for row in results}
    expected = {(study, tuple(row["key"])) for study, row in requested_cells(selections)}
    if len(scores) != len(results) or set(scores) != expected:
        raise ValueError("Tests must cover the selected heatmaps and frontiers exactly")
    data = read(HERE / "data/plot_data.json")
    for family, panel in data["mechanisms"].items():
        for mechanism in panel["series"]:
            panel["series"][mechanism] = [[scores["mechanisms", (family, mechanism, width, reach)]
                                           for reach in panel["x"]] for width in panel["y"]]
    scaling = data["resource_scaling"]
    frontiers = {(row["family"], row["R"]): row["Hd"] for row in selections["frontiers"]}
    for family in ("transformer", "mamba2"):
        scaling[family + "_Hd"] = [frontiers[family, R] for R in scaling["R"]]
        scaling[family + "_score"] = [scores["scaling", (family, R, frontiers[family, R])]
                                      if frontiers[family, R] is not None else None for R in scaling["R"]]
    first_tf, first_ssm = scaling["transformer_Hd"][0], scaling["mamba2_Hd"][0]
    scaling["log_reference"] = [first_tf * math.log2(R) / math.log2(scaling["R"][0])
                                if first_tf is not None else None for R in scaling["R"]]
    scaling["linear_reference"] = [first_ssm * R / scaling["R"][0]
                                   if first_ssm is not None else None for R in scaling["R"]]
    output.mkdir(parents=True, exist_ok=True)
    (output / "plot_data.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    counts = {}
    for family, panel in data["mechanisms"].items():
        for mechanism, matrix in panel["series"].items():
            values = [value for row in matrix for value in row]
            counts[mechanism] = dict(reached=sum(value is not None and value >= .8 for value in values), cells=len(values))
    selected = {tuple(row["key"]): row for row in selections["scaling"]}
    rows = []
    for row in selections["frontiers"]:
        key = (row["family"], row["R"], row["Hd"])
        rows.append(dict(**row, validation=selected[key]["validation"] if row["Hd"] is not None else None,
                         test=scores["scaling", key] if row["Hd"] is not None else None))
    print(json.dumps(dict(heatmap_counts=counts, frontiers=rows), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grid", "train", "select", "test", "summarize"))
    parser.add_argument("--study", choices=STUDIES, default="transformer_mechanisms")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=REPO / "outputs/practical_case2b/beta_bernoulli")
    parser.add_argument("--input", type=pathlib.Path, default=HERE / "data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "grid":
        cells = experiment_grid(args.study, load_config())
        print(json.dumps(dict(study=args.study, groups=len(cells), jobs=cells), indent=2))
    elif args.action == "train":
        run_one(args.study, args.index, args.output, device_from_name(args.device))
    elif args.action == "select":
        select(args.output)
    elif args.action == "test":
        test(args.output, device_from_name(args.device))
    else:
        summarize(args.input, args.output)


if __name__ == "__main__":
    main()
