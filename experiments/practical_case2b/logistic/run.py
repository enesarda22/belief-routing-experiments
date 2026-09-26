"""Reproduce the reported logistic content-routing grid, selection and tests.

Each train command handles one seed/rate group. Transformer groups share a
6,000-update parent across contexts. All selection uses validation, never test.
The fixed learning-rate grids are specified per cell.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

import curriculum
import models
import task

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_config():
    return read(HERE / "config.json")


def grid(study, cfg):
    """Group cells by their shared seed, rate and training trajectory."""
    groups = {}
    for specification in cfg["cells"][study]:
        key = specification["key"]
        family = key[0]
        if study == "mechanisms":
            _, mechanism, width, reach = key
            R = 32
        else:
            _, R, width = key
            mechanism = "softmax" if family == "transformer" else "full"
            reach = 256 if family == "transformer" else 1
        seeds = cfg["transformer_training"]["paired_seeds"] if family == "transformer" else cfg["mechanism_heatmaps"]["mamba2"]["paired_seeds"]
        for seed, identity in enumerate(seeds):
            for rate in specification["rates"]:
                group_key = (family, mechanism, R, width, None if family == "transformer" else reach, seed, rate)
                if group_key not in groups:
                    cell = dict(R=R, Hd=width, mechanism=mechanism, seed=seed,
                                lr=rate, **identity)
                    cell.update(L=256) if family == "transformer" else cell.update(d_conv=reach)
                    groups[group_key] = dict(study=study, family=family, cell=cell, contexts=[])
                if family == "transformer" and reach not in groups[group_key]["contexts"]:
                    groups[group_key]["contexts"].append(reach)
    jobs = [dict(index=index, **job) for index, job in enumerate(groups.values())]
    if study == "scaling":
        # R32/L256 and full-Mamba conv1 are identical experiments in both plots.
        shared = grid("mechanisms", cfg)
        for job in jobs:
            if job["cell"]["R"] != 32:
                continue
            for owner in shared:
                if owner["family"] == job["family"] and owner["cell"] == job["cell"]:
                    job["shared_group"] = owner["index"]
                    break
    return jobs


def build_model(job, cfg, device, context=None):
    cell = dict(job["cell"])
    if context is not None:
        cell["L"] = context
    dimension = models.dimension(cell["R"], cfg)
    if job["family"] == "transformer":
        return models.transformer_mechanism_model(cell, dimension, cfg, device)
    specification = models.mamba_spec(cfg)
    if cell["Hd"] <= 4096:
        return models.mamba_model(cell, dimension, cfg, specification, device)
    state_size = cell["Hd"] // 128
    model = models.MambaStack(dimension, state_size, 1, True, specification, 1 + cfg["task"]["arms"])
    target = models._portable_state(model)
    state = models._nested_mamba_state(models.extended_master(cell, dimension, cfg, specification),
                                       target, state_size, 128, specification)
    model.load_state_dict(state, strict=True)
    return model.to(device)


def build(job, cfg, device, context=None):
    model = build_model(job, cfg, device, context)
    projection = model.emb if job["family"] == "transformer" else model.inp
    model._teacher_weight = projection.weight.detach().clone()
    model._teacher_bias = projection.bias.detach().clone()
    if job["family"] == "mamba":
        model._teacher_pinv = curriculum.alignment_decoder(
            model._teacher_weight, job["cell"]["R"], cfg, device)
    return model


def state(model, optimizer, step):
    curriculum.require_finite(model.state_dict())
    curriculum.require_finite(optimizer.state_dict())
    return dict(model=curriculum.portable(model.state_dict()),
                optimizer=curriculum.portable(optimizer.state_dict()), global_step=step,
                teacher_weight=curriculum.portable(model._teacher_weight),
                teacher_bias=curriculum.portable(model._teacher_bias),
                teacher_pinv=curriculum.portable(getattr(model, "_teacher_pinv", None)),
                rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                         torch_cpu=torch.get_rng_state(),
                         torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def restore(job, cfg, model, saved, device):
    model._teacher_weight = saved["teacher_weight"].to(device).clone()
    model._teacher_bias = saved["teacher_bias"].to(device).clone()
    if saved["teacher_pinv"] is not None:
        model._teacher_pinv = saved["teacher_pinv"].to(device).clone()
    optimizer = curriculum.partition(job, cfg, model, saved["global_step"] > curriculum.cutoff(job))
    curriculum.restore_training_state(model, optimizer, saved, device)
    return optimizer


def bank(R, cfg, seed, episodes):
    value = task.generate_staggered(episodes, seed, cfg["task"]["arms"], R,
                                    cfg["task"]["sequence_length"], cfg)
    oracle = task.logistic_oracle(value, cfg)
    return value, oracle


def kl(p, q):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def evaluate(model, data, oracle, device):
    """Inference: only observable tokens, with no teacher or pairing hook."""
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(data["tokens"]), 16):
            tokens = torch.from_numpy(data["tokens"][start:start + 16]).to(device)
            values.append(model(tokens).cpu().numpy()[..., 0])
    model.train()
    logits = np.concatenate(values)
    if not np.isfinite(logits).all():
        raise FloatingPointError("nonfinite evaluation logits")
    with np.errstate(over="ignore"):
        probability = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    numerator = (kl(oracle, probability) * data["arrived"]).sum(axis=1)
    denominator = (kl(oracle, .5) * data["arrived"]).sum(axis=1)
    if not np.isfinite(numerator).all() or denominator.sum() <= 0:
        raise FloatingPointError("invalid KL sums")
    score = float(1 - numerator.sum() / denominator.sum())
    return score, numerator, denominator


def train_branch(job, cfg, device, directory, validation, oracle, context=None, parent=None):
    directory.mkdir(parents=True, exist_ok=False)
    model = build(job, cfg, device, context)
    optimizer = curriculum.partition(job, cfg, model, False) if parent is None else restore(job, cfg, model, parent, device)
    start = 0 if parent is None else 6001
    stop = 6000 if job["family"] == "transformer" and parent is None else 12000
    points = cfg[job["family"] + "_training"]["checkpoints"]
    outcome = dict(job=job, context=context, status="complete", curves=[], divergence=None)
    checkpoint = None
    begin = time.monotonic()
    if parent is not None:
        torch.save(state(model, optimizer, 6000), directory / "step_06000.pt")
    try:
        for step in range(start, stop + 1):
            if step:
                if step == curriculum.cutoff(job) + 1:
                    optimizer = curriculum.partition(job, cfg, model, True)
                batch = task.generate_staggered(cfg["shared_training"]["batch_size"],
                    job["cell"]["stream_base"] + step, cfg["task"]["arms"],
                    job["cell"]["R"], cfg["task"]["sequence_length"], cfg)
                curriculum.update(job, cfg, model, optimizer, batch, device, step)
            if step in points:
                checkpoint = state(model, optimizer, step)
                score, _, _ = evaluate(model, validation, oracle, device)
                path = directory / f"step_{step:05d}.pt"
                torch.save(checkpoint, path)
                outcome["curves"].append(dict(step=step, score=score, checkpoint=path.name))
    except FloatingPointError as error:
        outcome.update(status="diverged", divergence=dict(step=step, reason=str(error)))
        torch.save(dict(model=curriculum.portable(model.state_dict()),
                        optimizer=curriculum.portable(optimizer.state_dict()), step=step),
                   directory / "failure_state.pt")
    outcome["elapsed_seconds"] = time.monotonic() - begin
    write(directory / "result.json", outcome)
    return outcome, checkpoint if outcome["status"] == "complete" else None


def train(study, index, output, device):
    cfg = load_config()
    job = grid(study, cfg)[index]
    if (output / "selections.json").exists():
        raise RuntimeError("Selection is complete; training cannot continue in this output directory.")
    directory = output / study / f"group_{index:05d}"
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / "config.json", cfg)
    if "shared_group" in job:
        write(directory / "shared.json", dict(study="mechanisms", index=job["shared_group"]))
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    R = job["cell"]["R"]
    validation, oracle = bank(R, cfg, cfg["validation_seeds"][str(R)],
                              cfg["shared_training"]["validation_episodes"])
    if job["family"] == "mamba":
        train_branch(job, cfg, device, directory / "trajectory", validation, oracle)
    else:
        parent_result, parent = train_branch(job, cfg, device, directory / "parent", validation, oracle, 256)
        for context in job["contexts"]:
            child = directory / f"context_{context}"
            if parent is None:
                write(child / "result.json", dict(job=job, context=context, status="blocked_parent",
                      curves=[], divergence=parent_result["divergence"]))
            else:
                train_branch(job, cfg, device, child, validation, oracle, context, parent)


def choose(candidates):
    """Best eligible update-12000 validation; ties use lower seed, then rate."""
    eligible = []
    for candidate in candidates:
        if candidate["status"] in ("diverged", "blocked_parent"):
            continue
        if candidate["status"] != "complete":
            raise ValueError("Missing operational outcome")
        points = [point for point in candidate["curves"] if point["step"] == 12000]
        if len(points) != 1 or not math.isfinite(points[0]["score"]):
            raise ValueError("A completed trajectory must have one finite final validation score")
        eligible.append(dict(points[0], job=candidate["job"], context=candidate["context"],
                             directory=candidate["directory"]))
    if not eligible:
        return None
    return max(eligible, key=lambda p: (p["score"],
               -p["job"]["cell"]["initialization"], -p["job"]["cell"]["lr"]))


def key_for(job, context):
    cell = job["cell"]
    if job["study"] == "scaling":
        return [job["family"], cell["R"], cell["Hd"]]
    return [job["family"], cell["mechanism"], cell["Hd"], context if job["family"] == "transformer" else cell["d_conv"]]


def select(output):
    """Select final validation winners before reading any independent test."""
    cfg = load_config()
    selections, candidates = dict(frontiers=[]), {}
    mechanism_jobs = grid("mechanisms", cfg)
    for study in ("mechanisms", "scaling"):
        by_cell = {tuple(row["key"]): [] for row in cfg["cells"][study]}
        for job in grid(study, cfg):
            directory = output / study / f"group_{job['index']:05d}"
            if read(directory / "config.json") != cfg:
                raise ValueError("A training group used a different configuration.")
            branches = [f"context_{L}" for L in job["contexts"]] if job["family"] == "transformer" else ["trajectory"]
            for branch in branches:
                source = directory
                expected = job
                if "shared_group" in job:
                    expected = mechanism_jobs[job["shared_group"]]
                    source = output / "mechanisms" / f"group_{job['shared_group']:05d}"
                record = read(source / branch / "result.json")
                if record["job"] != expected or record["status"] not in ("complete", "diverged", "blocked_parent"):
                    raise ValueError("Missing or inconsistent operational outcome")
                record["job"] = job
                record["directory"] = str((source / branch).relative_to(output))
                by_cell[tuple(key_for(job, record["context"]))].append(record)
        selections[study], candidates[study] = [], []
        for key, records in by_cell.items():
            winner = choose(records)
            row = dict(key=list(key), seed=None, rate=None, validation=None)
            if winner is not None:
                row.update(seed=winner["job"]["cell"]["initialization"], rate=winner["job"]["cell"]["lr"],
                           validation=winner["score"], job=winner["job"], context=winner["context"],
                           directory=winner["directory"], checkpoint=winner["checkpoint"])
            selections[study].append(row)
            for record in records:
                final = choose([record])
                cell = record["job"]["cell"]
                candidates[study].append(dict(cell=list(key), seed=cell["initialization"],
                                              rate=cell["lr"], score=final["score"] if final else None))
    for family in ("transformer", "mamba"):
        for R in cfg["resource_scaling"]["candidate_keys"]:
            passed = [c["key"][2] for c in selections["scaling"]
                      if c["key"][:2] == [family, R] and c["validation"] is not None and c["validation"] >= .8]
            selections["frontiers"].append(dict(family=family, R=R, Hd=min(passed) if passed else None))
    write(output / "config.json", cfg)
    write(output / "candidates.json", candidates)
    write(output / "selections.json", selections)


def requested_cells(selections):
    """Mechanism heatmaps, selected frontiers and the two reported diagnostics."""
    requests = [("mechanisms", c) for c in selections["mechanisms"]]
    scaling = {tuple(c["key"]): c for c in selections["scaling"]}
    for frontier in selections["frontiers"]:
        if frontier["Hd"] is not None:
            requests.append(("scaling", scaling[frontier["family"], frontier["R"], frontier["Hd"]]))
    # The two R128 null-frontier diagnostics are reported in the paper text.
    requests.extend(("scaling", c) for c in selections["scaling"] if c["key"] in [["mamba", 128, 8192], ["mamba", 128, 16384]])
    return list({(study, tuple(cell["key"])): (study, cell) for study, cell in requests}.values())


def test(output, device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selections = read(output / "selections.json")
    cfg = read(output / "config.json")
    seeds = {(study, tuple(cell["key"])): cell["test_seed"]
             for study, cells in cfg["cells"].items() for cell in cells}
    cache, results = {}, []
    # Claim the output before inference, so an interrupted test is not repeated.
    with (output / "test_results.json").open("x") as stream:
        for study, cell in requested_cells(selections):
            score = None
            if cell["validation"] is not None:
                seed = seeds[study, tuple(cell["key"])]
                R = cell["key"][1] if study == "scaling" else 32
                path = output / cell["directory"] / cell["checkpoint"]
                cache_key = (path, seed)
                if cache_key not in cache:
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    model = build_model(cell["job"], cfg, device, cell["context"])
                    model.load_state_dict(checkpoint["model"], strict=True)
                    data, oracle = bank(R, cfg, seed, cfg["test_episodes"])
                    checked = task.logistic_oracle(data, cfg, quadrature_order=512)
                    if np.max(np.abs(checked - oracle)) > 1e-6 or np.mean(np.abs(checked - oracle)) > 1e-8:
                        raise ValueError("Independent-bank quadrature guard failed")
                    cache[cache_key], _, _ = evaluate(model, data, oracle, device)
                score = cache[cache_key]
            results.append(dict(study=study, key=cell["key"], score=score))
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def summarize(directory, output):
    """Build plot data from bundled or reproduced final selections and tests."""
    selections = read(directory / "selections.json")
    tests = read(directory / "test_results.json")
    scores = {(r["study"], tuple(r["key"])): r["score"] for r in tests}
    expected = {(study, tuple(cell["key"])) for study, cell in requested_cells(selections)}
    if len(scores) != len(tests) or set(scores) != expected:
        raise ValueError("Test results must cover exactly the reported cells")
    data = read(HERE / "data/plot_data.json")
    for family, panel in data["mechanisms"].items():
        name = "mamba" if family == "mamba2" else family
        for mechanism in panel["series"]:
            panel["series"][mechanism] = [[scores["mechanisms", (name, mechanism, width, reach)]
                                           for reach in panel["x"]] for width in panel["y"]]
    frontiers = {(r["family"], r["R"]): r["Hd"] for r in selections["frontiers"]}
    for family, field in [("transformer", "transformer_Hd"), ("mamba", "mamba2_Hd")]:
        data["resource_scaling"][field] = [frontiers[family, R] for R in data["resource_scaling"]["R"]]
    scaling = data["resource_scaling"]
    rs = np.asarray(scaling["R"], dtype=float)
    first_transformer, first_mamba = scaling["transformer_Hd"][0], scaling["mamba2_Hd"][0]
    scaling["log_reference"] = ([None] * len(rs) if first_transformer is None
                                else (first_transformer * np.log(rs) / np.log(rs[0])).tolist())
    scaling["linear_reference"] = ([None] * len(rs) if first_mamba is None
                                   else (first_mamba * rs / rs[0]).tolist())
    output.mkdir(parents=True, exist_ok=True)
    (output / "plot_data.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    counts = {}
    for family, panel in data["mechanisms"].items():
        for mechanism, matrix in panel["series"].items():
            values = [value for row in matrix for value in row]
            counts[mechanism] = dict(reached=sum(value is not None and value >= .8 for value in values), cells=len(values))
    selected = {tuple(row["key"]): row for row in selections["scaling"]}
    frontiers = []
    for row in selections["frontiers"]:
        key = (row["family"], row["R"], row["Hd"])
        frontiers.append(dict(**row, validation=selected[key]["validation"] if row["Hd"] is not None else None,
                              test=scores["scaling", key] if row["Hd"] is not None else None))
    summary = dict(heatmap_counts=counts, frontiers=frontiers)
    if (directory / "candidates.json").exists():
        maxima = {}
        reported = {(row["family"], row["R"], row["Hd"])
                    for row in selections["frontiers"]} | {("transformer", 128, 64)}
        for row in read(directory / "candidates.json")["scaling"]:
            family, R, width = row["cell"]
            if (family, R, width) not in reported:
                continue
            key = family, R, width, row["seed"]
            if row["score"] is not None:
                maxima[key] = max(maxima.get(key, -math.inf), row["score"])
        summary["per_seed_best_final_validation"] = [dict(family=k[0], R=k[1], Hd=k[2], seed=k[3], score=v)
                                                       for k, v in sorted(maxima.items())]
    print(json.dumps(summary, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "train", "select", "test", "summarize"))
    parser.add_argument("--study", choices=("mechanisms", "scaling"), default="mechanisms")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/practical_case2b/logistic")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input", type=Path, default=HERE / "data", help="Bundled or reproduced data for summarize")
    args = parser.parse_args()
    if args.action == "list":
        jobs = grid(args.study, load_config())
        print(json.dumps(dict(study=args.study, groups=len(jobs), jobs=jobs), indent=2))
    elif args.action == "train":
        train(args.study, args.index, args.output, torch.device(args.device))
    elif args.action == "select":
        select(args.output)
    elif args.action == "test":
        test(args.output, torch.device(args.device))
    elif args.action == "summarize":
        summarize(args.input, args.output)


if __name__ == "__main__":
    main()
