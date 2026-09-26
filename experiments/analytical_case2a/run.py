"""Learn positional assembly in the paper's Gaussian analytical classes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from belief_routing.models.analytical import Attention, SSM, SSMLayerSpec
from belief_routing.worlds import Case2aWorld


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
DEFAULT_OUTPUT = HERE.parents[1] / "outputs" / "analytical_case2a"


def resources() -> list[dict]:
    return [
        dict(model=model, depth=depth, Hd=width, reach=reach)
        for model, reaches in (("attention", CONFIG["attention_contexts"]),
                               ("ssm", CONFIG["ssm_convolutions"]))
        for depth in CONFIG["depths"]
        for width in CONFIG["Hd"]
        for reach in reaches
    ]


def cells() -> list[dict]:
    return [
        dict(resource, resource_index=i, seed=seed, learning_rate=lr)
        for i, resource in enumerate(resources())
        for seed in CONFIG["seeds"]
        for lr in CONFIG["learning_rates"]
    ]


def make_world(device: str) -> Case2aWorld:
    cfg = CONFIG["world"]
    identity = torch.eye(cfg["dimension"], device=device)
    return Case2aWorld(
        identity, identity, cfg["noise_variance"], route_lag=cfg["route_lag"]
    )


def build_model(cell: dict, device: str) -> torch.nn.Module:
    torch.manual_seed(cell["seed"])
    common = dict(
        input_dim=2 * CONFIG["world"]["dimension"] + 1,
        residual_dim=CONFIG["d_model"], num_heads=CONFIG["num_heads"],
    )
    width = cell["Hd"] // CONFIG["num_heads"]
    if cell["model"] == "attention":
        model = Attention(
            **common, head_dim=width, context_length=cell["reach"],
            layer_types=("linear",) * cell["depth"],
        )
    else:
        model = SSM(
            **common, state_dim=width,
            layers=(SSMLayerSpec(
                convolution_width=cell["reach"], transition="fixed",
                initial_decay=CONFIG["initial_decay"],
            ),) * cell["depth"],
        )
    # Initial output scaling compensates partly for raw attention sums.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.zero_()
        if cell["model"] == "attention":
            for layer in model.layers:
                layer.output.weight.div_(math.sqrt(cell["reach"]))
                # Dampen random content scores, leaving positional gain unchanged.
                scale = cell["reach"] ** -0.25
                layer.query.weight.mul_(scale)
                layer.key.weight.mul_(scale)
    return model.to(device)


def validation_bank(world: Case2aWorld, device: str) -> list:
    cfg = CONFIG["validation"]
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    return [
        world.sample(
            min(cfg["batch_size"], cfg["episodes"] - start),
            CONFIG["world"]["horizon"], generator=generator, with_bayes=True,
        )
        for start in range(0, cfg["episodes"], cfg["batch_size"])
    ]


@torch.no_grad()
def evaluate(model: torch.nn.Module, bank: list) -> dict:
    model.eval()
    regret, prior, matched_regret, episodes = 0.0, 0.0, 0.0, 0
    for batch in bank:
        prediction = model(batch.tokens)
        if not torch.isfinite(prediction).all():
            return {"finite": False, "regret": None, "score": None}
        error = (prediction - batch.bayes).square()
        if not torch.isfinite(error.sum()):
            return {"finite": False, "regret": None, "score": None}
        regret += error.sum().item()
        matched_regret += error[:, batch.matched_target_mask].sum().item()
        prior += batch.bayes.square().sum().item()
        episodes += len(prediction)
    model.train()
    return {
        "finite": True, "regret": regret / episodes,
        "matched_regret": matched_regret / episodes,
        "prior_regret": prior / episodes, "score": 1.0 - regret / prior,
    }


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_optimizer(model: torch.nn.Module, learning_rate: float):
    cfg = CONFIG["training"]
    return torch.optim.AdamW(
        model.parameters(), lr=learning_rate,
        betas=tuple(cfg["betas"]), eps=cfg["eps"],
        weight_decay=cfg["weight_decay"], foreach=False, fused=False,
    )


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
    optimizer = make_optimizer(model, cell["learning_rate"])
    checkpoints = sorted(set(
        [s for s in CONFIG["checkpoints"] if s <= total_steps] + [total_steps]
    ))
    history, training_log, best = [], [], None
    start = time.monotonic()
    status, failure_step = "complete", None
    for step in range(1, total_steps + 1):
        batch = world.sample(
            cfg["batch_size"], CONFIG["world"]["horizon"], generator=generator,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = (model(batch.tokens) - batch.targets).square().mean()
        if not torch.isfinite(loss):
            status, failure_step = "nonfinite_loss", step
            break
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gradient_clip"]
        )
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
    seen = [r["index"] for r in runs]
    if len(set(seen)) != len(seen):
        raise ValueError("Duplicate run indices")
    for run in runs:
        index = run["index"]
        if not 0 <= index < len(expected) or run["cell"] != expected[index] or run["config"] != CONFIG:
            raise ValueError("Result does not match this configuration")
        if run["steps_requested"] != CONFIG["training"]["steps"]:
            raise ValueError("Results must use the configured training duration")
    selected = []
    for i, resource in enumerate(resources()):
        group = [r for r in runs if r["cell"]["resource_index"] == i]
        # Exclude the whole run if training diverged, including earlier checkpoints.
        eligible = [r for r in group if r["status"] == "complete"]
        candidates = [(r, m) for r in eligible for m in r["history"] if m["finite"]]
        def rank(pair):
            run, metrics = pair
            return (-metrics["score"], metrics["step"], run["cell"]["seed"],
                    run["cell"]["learning_rate"], run["index"])
        winner = min(candidates, key=rank) if candidates else None
        selected.append(dict(
            resource, results=len(group), complete=sum(r["status"] == "complete" for r in group),
            winner=None if winner is None else dict(
                index=winner[0]["index"], seed=winner[0]["cell"]["seed"],
                learning_rate=winner[0]["cell"]["learning_rate"], **winner[1],
            ),
            solved=sum(r["best"]["score"] >= 0.8 for r in eligible),
            failures=[dict(index=r["index"], learning_rate=r["cell"]["learning_rate"],
                           status=r["status"], step=r["failure_step"])
                      for r in group if r["status"] != "complete"],
        ))
    summary = dict(
        config=CONFIG, expected=len(expected), received=len(runs),
        missing=sorted(set(range(len(expected))) - set(seen)), resources=selected,
        gpu_hours=sum(r["seconds"] for r in runs) / 3600,
    )
    save_json(output / "summary.json", summary)
    if not summary["missing"]:
        save_json(output / "plot_data.json", plot_data(selected))
    return summary


def plot_data(selected: list[dict]) -> dict:
    grids = []
    for model, reaches in (("attention", CONFIG["attention_contexts"]),
                           ("ssm", CONFIG["ssm_convolutions"])):
        for depth in CONFIG["depths"]:
            winners = {(r["Hd"], r["reach"]): r["winner"] for r in selected
                       if (r["model"], r["depth"]) == (model, depth)}
            values = [[None if winners[width, reach] is None else
                       winners[width, reach]["score"] for reach in reaches]
                      for width in CONFIG["Hd"]]
            grids.append(dict(model=model, depth=depth, Hd=CONFIG["Hd"],
                              reach=reaches, values=values))
    short_convolution = [dict(Hd=r["Hd"], solved=r["solved"], attempts=r["results"])
                         for r in selected if r["model"] == "ssm" and r["depth"] == 2
                         and r["reach"] == 3 and r["Hd"] >= 2]
    failed_rates = {}
    for resource in selected:
        for failure in resource["failures"]:
            rate = str(failure["learning_rate"])
            failed_rates[rate] = failed_rates.get(rate, 0) + 1
    return dict(world=CONFIG["world"], grids=grids,
                attempts=sum(r["results"] for r in selected),
                numerical_divergences_by_rate=failed_rates,
                short_convolution_solve_counts=short_convolution)


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    ranges = {}
    for grid in data["grids"]:
        model, depth = grid["model"], grid["depth"]
        if (model, depth) == ("attention", 2):
            widths, reaches = [h for h in grid["Hd"] if h >= 2], [64, 96]
            name = "two_layer_attention_Hd_at_least_2_L64_96"
        elif (model, depth) == ("ssm", 1):
            widths, reaches = grid["Hd"], [r for r in grid["reach"] if r >= 5]
            name = "one_layer_ssm_convolution_at_least_5"
        elif (model, depth) == ("ssm", 2):
            widths, reaches = [h for h in grid["Hd"] if h >= 2], [3]
            name = "two_layer_ssm_Hd_at_least_2_convolution_3"
        else:
            continue
        values = [grid["values"][grid["Hd"].index(h)][grid["reach"].index(r)]
                  for h in widths for r in reaches]
        ranges[name] = [min(values), max(values)]
    return dict(score_ranges=ranges, attempts=data["attempts"],
                numerical_divergences_by_rate=data["numerical_divergences_by_rate"],
                short_convolution_solve_counts=data["short_convolution_solve_counts"])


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
