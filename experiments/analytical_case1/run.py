"""Train analytical one-layer attention around its predicted L^star."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from tpomdp.models.analytical import Attention
from tpomdp.theory import belief_spectrum, optimal_attention_window
from tpomdp.worlds import Case1World


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
DEFAULT_OUTPUT = HERE.parents[1] / "outputs" / "analytical_case1"


@dataclass(frozen=True)
class Cell:
    index: int
    horizon: int
    ratio_index: int
    ratio_label: str
    requested_ratio: float
    optimal_window: float
    context_length: int
    seed: int

    @property
    def realized_ratio(self) -> float:
        return self.context_length / self.optimal_window

    @property
    def stem(self) -> str:
        return f"T{self.horizon}_r{self.ratio_index}_seed{self.seed}"


def world_matrices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    world = CONFIG["world"]
    sigma_x = torch.tensor(world["sigma_x"], dtype=torch.float32, device=device)
    sigma_theta = torch.tensor(
        world["sigma_theta"], dtype=torch.float32, device=device
    )
    return sigma_x, sigma_theta


def make_world(device: torch.device) -> Case1World:
    sigma_x, sigma_theta = world_matrices(device)
    return Case1World(sigma_x, sigma_theta, CONFIG["world"]["noise_variance"])


def all_cells() -> list[Cell]:
    sigma_x, sigma_theta = world_matrices(torch.device("cpu"))
    cells: list[Cell] = []
    for horizon in CONFIG["horizons"]:
        optimum = optimal_attention_window(
            horizon,
            sigma_x,
            sigma_theta,
            CONFIG["world"]["noise_variance"],
        )
        for ratio_index, ratio in enumerate(CONFIG["window_ratios"]):
            length = max(1, round(ratio["value"] * optimum))
            for seed in CONFIG["seeds"]:
                cells.append(
                    Cell(
                        index=len(cells),
                        horizon=horizon,
                        ratio_index=ratio_index,
                        ratio_label=ratio["label"],
                        requested_ratio=ratio["value"],
                        optimal_window=optimum,
                        context_length=length,
                        seed=seed,
                    )
                )
    return cells


def build_model(cell: Cell, device: torch.device) -> Attention:
    torch.manual_seed(cell.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(cell.seed)
    model_config = CONFIG["model"]
    model = Attention(
        input_dim=5,
        residual_dim=model_config["residual_dim"],
        head_dim=model_config["head_dim"],
        num_heads=model_config["num_heads"],
        context_length=cell.context_length,
        layer_types=("linear",),
        output_dim=1,
        use_position_bias=model_config["use_position_bias"],
    ).to(device)

    # Affine offsets create a context-length-dependent mean in raw linear
    # attention, so use the same neutral zero-bias start in every cell.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.zero_()
        model.layers[0].output.weight.div_(math.sqrt(cell.context_length))
    return model


@torch.no_grad()
def plant_uniform_witness(
    model: Attention, sigma_x: torch.Tensor, context_length: int
) -> None:
    """Set the model to the uniform kernel from Proposition 1."""
    for parameter in model.parameters():
        parameter.zero_()
    model.embedding.weight[:5, :5] = torch.eye(
        5, dtype=sigma_x.dtype, device=sigma_x.device
    )
    layer = model.layers[0]
    layer.query.weight[:, :2] = torch.linalg.inv(sigma_x) / context_length
    layer.key.weight[:, 3:5] = torch.eye(
        2, dtype=sigma_x.dtype, device=sigma_x.device
    )
    layer.value.weight[0, 2] = 1.0
    layer.output.weight[5, 0] = 1.0
    model.readout.weight[0, 5] = 1.0


def uniform_prediction(
    batch, sigma_x: torch.Tensor, context_length: int
) -> torch.Tensor:
    evidence = batch.regressors[:, :-1] * batch.observations[:, :-1, None]
    prefix = evidence.cumsum(dim=1)
    if context_length < evidence.shape[1]:
        before = torch.cat(
            [
                torch.zeros_like(prefix[:, :context_length]),
                prefix[:, :-context_length],
            ],
            dim=1,
        )
        prefix = prefix - before
    belief = (prefix @ torch.linalg.inv(sigma_x).T) / context_length
    return (batch.regressors[:, 1:] * belief).sum(dim=-1)


def paired_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def check_output_config(output_dir: Path) -> None:
    """Keep one readable config snapshot beside a set of result files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "config.json"
    if path.exists() and json.loads(path.read_text()) != CONFIG:
        raise RuntimeError(f"{output_dir} contains results from another config")
    if not path.exists():
        path.write_text(json.dumps(CONFIG, indent=2) + "\n")


@torch.no_grad()
def evaluate(
    model: Attention, world: Case1World, cell: Cell
) -> tuple[float, float]:
    training = CONFIG["training"]
    episodes = training["evaluation_episodes"]
    batch_size = max(1, training["evaluation_tokens_per_batch"] // cell.horizon)
    generator = paired_generator(world.sigma_x.device, 20_000 + cell.horizon)
    model_regret = 0.0
    witness_regret = 0.0
    completed = 0
    model.eval()
    while completed < episodes:
        size = min(batch_size, episodes - completed)
        batch = world.sample(
            size, cell.horizon, generator=generator, with_bayes=True
        )
        prediction = model(batch.tokens)
        witness = uniform_prediction(batch, world.sigma_x, cell.context_length)
        model_regret += float((prediction - batch.bayes).square().sum())
        witness_regret += float((witness - batch.bayes).square().sum())
        completed += size
    return model_regret / episodes, witness_regret / episodes


def train_cell(
    cell: Cell,
    device: torch.device,
    output_dir: Path,
    *,
    steps: int | None = None,
    overwrite: bool = False,
) -> Path:
    training = CONFIG["training"]
    steps = training["steps"] if steps is None else steps
    suffix = "" if steps == training["steps"] else f"_steps{steps}"
    result_path = output_dir / f"{cell.stem}{suffix}.json"
    checkpoint_path = output_dir / f"{cell.stem}{suffix}.pt"
    check_output_config(output_dir)
    if result_path.exists() and checkpoint_path.exists() and not overwrite:
        print(f"skip {cell.index}: {result_path.name}", flush=True)
        return result_path

    model = build_model(cell, device)
    world = make_world(device)
    batch_size = max(
        training["minimum_batch_size"],
        min(training["maximum_batch_size"], training["tokens_per_step"] // cell.horizon),
    )
    generator = paired_generator(device, 10_000 + 10 * cell.horizon + cell.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    losses: list[dict[str, float | int]] = []
    report_every = max(1, steps // 10)

    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch = world.sample(batch_size, cell.horizon, generator=generator)
        loss = (model(batch.tokens) - batch.targets).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), training["gradient_clip"]
        )
        optimizer.step()
        scheduler.step()
        if step == 1 or step % report_every == 0 or step == steps:
            losses.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "gradient_norm": float(gradient_norm),
                }
            )

    validation_regret, witness_regret = evaluate(model, world, cell)
    elapsed = time.perf_counter() - started
    _, _, belief_variance, innovation_variance = belief_spectrum(
        world.sigma_x, world.sigma_theta, world.noise_variance
    )
    length = cell.context_length
    if length > cell.horizon:
        raise ValueError("the finite uniform-cost formula requires L <= T")
    theoretical_pre_bayes_cost = float(
        belief_variance.sum() * (length / 3 - 0.5 + 1 / (6 * length))
        + innovation_variance.sum()
        * (cell.horizon / length - 0.5 + 1 / (2 * length))
    )
    result = {
        "cell": {**asdict(cell), "realized_ratio": cell.realized_ratio},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": training["learning_rate"],
            "loss_trace": losses,
        },
        "validation": {
            "episodes": training["evaluation_episodes"],
            "cumulative_regret": validation_regret,
            "uniform_witness_cumulative_regret": witness_regret,
            "uniform_witness_pre_bayes_cost": theoretical_pre_bayes_cost,
        },
        "device": str(device),
        "elapsed_seconds": elapsed,
    }
    torch.save(model.state_dict(), checkpoint_path)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"done {cell.index}: T={cell.horizon} L={length} seed={cell.seed} "
        f"regret={validation_regret:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return result_path


def verify() -> None:
    device = torch.device("cpu")
    cell = all_cells()[0]
    cell = Cell(
        index=cell.index,
        horizon=7,
        ratio_index=cell.ratio_index,
        ratio_label=cell.ratio_label,
        requested_ratio=cell.requested_ratio,
        optimal_window=cell.optimal_window,
        context_length=3,
        seed=cell.seed,
    )
    world = make_world(device)
    model = build_model(cell, device).double()
    world = Case1World(
        world.sigma_x.double(), world.sigma_theta.double(), world.noise_variance
    )
    plant_uniform_witness(model, world.sigma_x, cell.context_length)
    batch = world.sample(8, cell.horizon, generator=paired_generator(device, 123))
    expected = uniform_prediction(batch, world.sigma_x, cell.context_length)
    torch.testing.assert_close(model(batch.tokens), expected, rtol=1e-11, atol=1e-11)
    print("PASS: analytical attention exactly realizes the fixed-L uniform kernel")


def summarize(output_dir: Path) -> Path:
    check_output_config(output_dir)
    rows = []
    missing = []
    for cell in all_cells():
        path = output_dir / f"{cell.stem}.json"
        if not path.exists():
            missing.append(cell.index)
            continue
        rows.append(json.loads(path.read_text()))
    if missing:
        raise RuntimeError(f"missing {len(missing)} cells: {missing}")

    groups = []
    for horizon in CONFIG["horizons"]:
        for ratio_index, ratio in enumerate(CONFIG["window_ratios"]):
            group = [
                row
                for row in rows
                if row["cell"]["horizon"] == horizon
                and row["cell"]["ratio_index"] == ratio_index
            ]
            regrets = np.array(
                [row["validation"]["cumulative_regret"] for row in group]
            )
            witness = group[0]["validation"]["uniform_witness_cumulative_regret"]
            groups.append(
                {
                    "horizon": horizon,
                    "ratio_label": ratio["label"],
                    "requested_ratio": ratio["value"],
                    "realized_ratio": group[0]["cell"]["realized_ratio"],
                    "context_length": group[0]["cell"]["context_length"],
                    "mean_regret": float(regrets.mean()),
                    "standard_error": float(regrets.std(ddof=1) / math.sqrt(len(regrets))),
                    "seed_regrets": regrets.tolist(),
                    "uniform_witness_regret": witness,
                    "uniform_witness_pre_bayes_cost": group[0]["validation"][
                        "uniform_witness_pre_bayes_cost"
                    ],
                }
            )

    summary = {
        "description": "Case 1 analytical attention L-star sweep",
        "config": CONFIG,
        "cells": len(rows),
        "groups": groups,
    }
    output_path = output_dir / "plot_data.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify")
    subparsers.add_parser("list")

    train = subparsers.add_parser("train")
    train.add_argument(
        "--cell", type=int, action="append",
        help="repeat to run selected cells; omit to run the full sweep",
    )
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    train.add_argument("--steps", type=int)
    train.add_argument("--overwrite", action="store_true")

    consolidate = subparsers.add_parser("summarize")
    consolidate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.command == "verify":
        verify()
    elif args.command == "list":
        for cell in all_cells():
            print(
                f"{cell.index:3d}  T={cell.horizon:4d}  L={cell.context_length:3d}  "
                f"L/L^star={cell.realized_ratio:.4f}  seed={cell.seed}"
            )
    elif args.command == "train":
        cells = all_cells()
        device = torch.device(args.device)
        selected = args.cell if args.cell is not None else range(len(cells))
        for index in selected:
            if not 0 <= index < len(cells):
                parser.error(f"cell must be between 0 and {len(cells) - 1}")
            train_cell(
                cells[index],
                device,
                args.output,
                steps=args.steps,
                overwrite=args.overwrite,
            )
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()
