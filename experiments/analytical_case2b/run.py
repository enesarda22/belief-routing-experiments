"""Train the paper's analytical models on Gaussian content routing."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from belief_routing.models.analytical import Attention, SSM, SSMLayerSpec
from belief_routing.worlds import Case2bWorld


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE.parents[1] / "outputs" / "analytical_case2b"
CONFIG = json.loads((HERE / "config.json").read_text())


def resources() -> list[dict]:
    return [
        dict(model=model, selective=selective, depth=2,
             num_heads=grid["num_heads"], Hd=width, reach=reach)
        for model, grid in CONFIG["grid"].items()
        for selective in (False, True)
        for width in grid["widths"]
        for reach in grid["reaches"]
    ]


def cells() -> list[dict]:
    return [
        dict(resource, resource_index=i, seed=seed, learning_rate=lr)
        for i, resource in enumerate(resources())
        for seed in CONFIG["seeds"]
        for lr in CONFIG["learning_rates"]
    ]


def make_world(device: str) -> Case2bWorld:
    cfg = CONFIG["world"]
    identity = torch.eye(cfg["dimension"], device=device)
    codebook = torch.tensor(cfg["codebook"], device=device, dtype=identity.dtype)
    return Case2bWorld(identity, identity, cfg["noise_variance"], codebook)


def build_model(cell: dict, device: str) -> torch.nn.Module:
    """Share random draws across each resource's selective/nonselective pair."""
    torch.manual_seed(cell["seed"])
    heads, depth = cell["num_heads"], cell["depth"]
    if depth != 2 or cell["Hd"] % heads:
        raise ValueError("Case 2.b requires depth two and Hd divisible by num_heads")
    common = dict(
        input_dim=2 * CONFIG["world"]["dimension"] + 1
        + 2 * len(CONFIG["world"]["codebook"][0]),
        residual_dim=CONFIG["d_model"], num_heads=heads,
    )
    if cell["model"] == "attention":
        model = Attention(
            **common, head_dim=cell["Hd"] // heads, context_length=cell["reach"],
            layer_types=("softmax" if cell["selective"] else "linear", "linear"),
        )
    elif cell["model"] == "ssm":
        model = SSM(
            **common, state_dim=cell["Hd"] // heads,
            layers=tuple(SSMLayerSpec(
                convolution_width=cell["reach"],
                transition="diagonal_sigmoid" if i == 0 and cell["selective"] else "fixed",
                initial_decay=CONFIG["initial_decay"],
            ) for i in range(depth)),
        )
    else:
        raise ValueError(f"Unknown model: {cell['model']}")
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.zero_()
        # Only unnormalized attention sums need this initial damping. Softmax
        # keeps its default random scale; its logits must remain trainable.
        if cell["model"] == "attention":
            for layer in model.layers:
                if layer.layer_type == "linear":
                    layer.output.weight.div_(math.sqrt(cell["reach"]))
                    layer.query.weight.mul_(cell["reach"] ** -0.25)
                    layer.key.weight.mul_(cell["reach"] ** -0.25)
    # The SSM gate bias remains logit(initial_decay), not zero. Its extra gate
    # tensors draw no random numbers, leaving common tensors matched exactly.
    return model.to(device)


def validation_bank(world: Case2bWorld, device: str) -> list:
    cfg = CONFIG["validation"]
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    return [world.sample(
        min(cfg["batch_size"], cfg["episodes"] - start),
        CONFIG["world"]["horizon"], generator=generator, with_bayes=True,
    ) for start in range(0, cfg["episodes"], cfg["batch_size"])]


@torch.no_grad()
def evaluate(model: torch.nn.Module, bank: list) -> dict:
    model.eval()
    regret, prior, matched_regret, matched_prior, episodes = 0., 0., 0., 0., 0
    try:
        for batch in bank:
            prediction = model(batch.tokens)
            error = (prediction - batch.bayes).square()
            if not torch.isfinite(error).all():
                return {"finite": False, "regret": None, "score": None}
            regret += error.sum().item()
            prior += batch.bayes.square().sum().item()
            mask = batch.matched_target_mask
            matched_regret += error[:, mask].sum().item()
            matched_prior += batch.bayes[:, mask].square().sum().item()
            episodes += len(prediction)
        if not all(math.isfinite(v) for v in (regret, prior, matched_regret, matched_prior)) or prior <= 0:
            return {"finite": False, "regret": None, "score": None}
        return dict(
            finite=True, regret=regret / episodes, prior_regret=prior / episodes,
            score=1.0 - regret / prior, matched_regret=matched_regret / episodes,
            matched_score=1.0 - matched_regret / matched_prior if matched_prior > 0 else None,
        )
    finally:
        model.train()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train(index: int, device: str, output: Path) -> dict:
    cell = cells()[index]
    run_dir = output / f"run_{index:04d}"
    if (run_dir / "result.json").exists():
        raise FileExistsError(f"Already finished: {run_dir}; use a different output directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    model, world = build_model(cell, device), make_world(device)
    bank = validation_bank(world, device)
    cfg = CONFIG["training"]
    generator = torch.Generator(device=device).manual_seed(
        cfg["data_seed_offset"] + cell["seed"]
    )
    total_steps = cfg["steps"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cell["learning_rate"],
        betas=tuple(cfg["betas"]), eps=cfg["eps"],
        weight_decay=cfg["weight_decay"], foreach=False, fused=False,
    )
    checkpoints = sorted(set(
        [s for s in CONFIG["checkpoints"] if s <= total_steps] + [total_steps]
    ))
    history, training_log, best = [], [], None
    start = time.monotonic()
    status, failure_step = "complete", None
    for step in range(1, total_steps + 1):
        batch = world.sample(cfg["batch_size"], CONFIG["world"]["horizon"], generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(batch.tokens) - batch.targets).square().mean()
        if not torch.isfinite(loss):
            status, failure_step = "nonfinite_loss", step
            break
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
        if not torch.isfinite(grad_norm):
            status, failure_step = "nonfinite_gradient", step
            break
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == total_steps:
            record = dict(step=step, loss=loss.item(), grad_norm=grad_norm.item(),
                          learning_rate=optimizer.param_groups[0]["lr"])
            training_log.append(record)
            print(json.dumps(record), flush=True)
        if step in checkpoints:
            metrics = dict(step=step, **evaluate(model, bank))
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
            if not metrics["finite"]:
                status, failure_step = "nonfinite_validation", step
                break
            if best is None or metrics["score"] > best["score"]:
                best = metrics
                torch.save(model.state_dict(), run_dir / "best.pt")
    if status == "complete":
        torch.save(model.state_dict(), run_dir / "final.pt")
    result = dict(
        index=index, cell=cell, config=CONFIG, status=status, failure_step=failure_step,
        steps_requested=total_steps, history=history, best=best,
        terminal=history[-1] if status == "complete" else None,
        training_log=training_log, seconds=time.monotonic() - start,
        parameter_count=sum(p.numel() for p in model.parameters()),
        torch_version=torch.__version__, device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
    )
    save_json(run_dir / "result.json", result)
    return result


def collect(output: Path) -> dict:
    runs = [json.loads(path.read_text()) for path in sorted(output.glob("run_*/result.json"))]
    expected = cells()
    seen = [run["index"] for run in runs]
    if len(set(seen)) != len(seen):
        raise ValueError("Duplicate run indices")
    for run in runs:
        index = run["index"]
        if not 0 <= index < len(expected) or run["cell"] != expected[index] or run["config"] != CONFIG:
            raise ValueError("Result does not match this configuration")
        if run["steps_requested"] != CONFIG["training"]["steps"]:
            raise ValueError("Results must use the configured training duration")
    resource_results = []
    scheduled = len(CONFIG["seeds"]) * len(CONFIG["learning_rates"])
    for i, resource in enumerate(resources()):
        group = sorted((run for run in runs if run["cell"]["resource_index"] == i), key=lambda r: r["index"])
        complete = [run for run in group if run["status"] == "complete"]
        # A later divergence invalidates the entire run, including earlier peaks.
        candidates = [(run, m) for run in complete for m in run["history"] if m["finite"]]
        winner = min(candidates, key=lambda pair: (
            -pair[1]["score"], pair[1]["step"], pair[0]["cell"]["seed"],
            pair[0]["cell"]["learning_rate"], pair[0]["index"],
        )) if candidates else None
        best_scores = [run["best"]["score"] for run in complete]
        resource_results.append(dict(
            resource, resource_index=i, scheduled=scheduled, results=len(group), complete=len(complete),
            winner=None if winner is None else dict(
                index=winner[0]["index"], seed=winner[0]["cell"]["seed"],
                learning_rate=winner[0]["cell"]["learning_rate"], **winner[1],
            ),
            solve_fraction=sum(score >= 0.8 for score in best_scores) / scheduled,
            run_level=[dict(
                index=run["index"], seed=run["cell"]["seed"], learning_rate=run["cell"]["learning_rate"],
                status=run["status"], eligible=run["status"] == "complete",
                best=run["best"], terminal=run["terminal"],
            ) for run in group],
            failures=[dict(index=run["index"], status=run["status"], step=run["failure_step"])
                      for run in group if run["status"] != "complete"],
        ))
    summary = dict(
        config=CONFIG, expected=len(expected), received=len(runs),
        missing=sorted(set(range(len(expected))) - set(seen)), resources=resource_results,
        run_hours=sum(run["seconds"] for run in runs) / 3600,
        gpu_hours=sum(run["seconds"] for run in runs if run["device"] == "cuda") / 3600,
    )
    save_json(output / "summary.json", summary)
    if not summary["missing"]:
        save_json(output / "plot_data.json", plot_data(resource_results))
    return summary


def plot_data(resource_results: list[dict]) -> dict:
    """Keep the figure values and the solve fractions discussed in the text."""
    lookup = {(r["model"], r["selective"], r["Hd"], r["reach"]): r
              for r in resource_results}
    panels = {}
    for model, grid in CONFIG["grid"].items():
        arms = ("linear", "softmax") if model == "attention" else ("fixed", "selective")
        for selective, arm in enumerate(arms):
            rows = [[lookup[model, bool(selective), width, reach]
                     for reach in grid["reaches"]] for width in grid["widths"]]
            panels[f"{model}_{arm}"] = dict(
                rows=grid["widths"], columns=grid["reaches"],
                max_score=[[r["winner"]["score"] if r["winner"] else None
                            for r in row] for row in rows],
                solve_fraction=[[r["solve_fraction"] for r in row] for row in rows],
            )
    return dict(cell_count=len(resource_results), total_attempts=len(cells()),
                attempts_per_cell=len(CONFIG["seeds"]) * len(CONFIG["learning_rates"]),
                panels=panels)


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    panels = data["panels"]
    softmax = panels["attention_softmax"]
    selected = [softmax["max_score"][i][j]
                for i, width in enumerate(softmax["rows"]) if width >= 4
                for j, length in enumerate(softmax["columns"]) if length >= 16]
    selective = panels["ssm_selective"]
    i, j = selective["rows"].index(16), selective["columns"].index(8)
    maximum = lambda name: max(v for row in panels[name]["max_score"] for v in row if v is not None)
    codebook = torch.tensor(CONFIG["world"]["codebook"], dtype=torch.float64)
    inner_products = codebook @ codebook.T
    inner_products.fill_diagonal_(0)
    return {
        "codebook_maximum_absolute_pairwise_inner_product": float(inner_products.abs().max()),
        "softmax_Hd_at_least_4_L_at_least_16": [min(selected), max(selected)],
        "linear_attention_maximum": maximum("attention_linear"),
        "fixed_ssm_maximum": maximum("ssm_fixed"),
        "selective_ssm_Hd16_convolution8": selective["max_score"][i][j],
        "selective_ssm_Hd16_convolution8_solved": round(selective["solve_fraction"][i][j] * data["attempts_per_cell"]),
        "attempts_per_cell": data["attempts_per_cell"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "train", "summarize"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input", type=Path, default=HERE / "data" / "plot_data.json",
                        help="plot data, or a directory of completed results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "list":
        print(json.dumps([dict(index=i, **cell) for i, cell in enumerate(cells())], indent=2))
    elif args.command == "summarize":
        if args.input.is_dir():
            collected = collect(args.input)
            if collected["missing"]:
                raise RuntimeError(f"missing {len(collected['missing'])} runs")
            args.input = args.input / "plot_data.json"
        print(json.dumps(summarize(args.input), indent=2))
    else:
        if args.index is None or not 0 <= args.index < len(cells()):
            parser.error("train requires a valid --index from list")
        train(args.index, args.device, args.output)


if __name__ == "__main__":
    main()
