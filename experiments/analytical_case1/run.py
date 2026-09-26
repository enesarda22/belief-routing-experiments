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

from belief_routing.models.analytical import Attention
from belief_routing.theory import belief_spectrum, optimal_attention_window
from belief_routing.worlds import Case1World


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
        residual_dim=model_config["d_model"],
        head_dim=model_config["headdim"],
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
) -> float:
    training = CONFIG["training"]
    episodes = training["evaluation_episodes"]
    batch_size = max(1, training["evaluation_tokens_per_batch"] // cell.horizon)
    generator = paired_generator(world.sigma_x.device, training["evaluation_seeds"][str(cell.horizon)])
    model_regret = 0.0
    completed = 0
    model.eval()
    while completed < episodes:
        size = min(batch_size, episodes - completed)
        batch = world.sample(
            size, cell.horizon, generator=generator, with_bayes=True
        )
        prediction = model(batch.tokens)
        model_regret += float((prediction - batch.bayes).square().sum())
        completed += size
    return model_regret / episodes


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
    generator = paired_generator(device, training["data_seed_offset"] + 10 * cell.horizon + cell.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch = world.sample(batch_size, cell.horizon, generator=generator)
        loss = (model(batch.tokens) - batch.targets).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), training["gradient_clip"]
        )
        optimizer.step()
        scheduler.step()
    validation_regret = evaluate(model, world, cell)
    elapsed = time.perf_counter() - started
    length = cell.context_length
    result = {
        "cell": {**asdict(cell), "realized_ratio": cell.realized_ratio},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": training["learning_rate"],
        },
        "validation": {
            "episodes": training["evaluation_episodes"],
            "cumulative_regret": validation_regret,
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


def consolidate(output_dir: Path) -> Path:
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
            groups.append(
                {
                    "horizon": horizon,
                    "ratio_label": ratio["label"],
                    "requested_ratio": ratio["value"],
                    "realized_ratio": group[0]["cell"]["realized_ratio"],
                    "context_length": group[0]["cell"]["context_length"],
                    "mean_regret": float(regrets.mean()),
                    "seed_regrets": regrets.tolist(),
                }
            )

    summary = {
        "horizons": CONFIG["horizons"],
        "groups": groups,
    }
    output_path = output_dir / "plot_data.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {output_path}")
    return output_path


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text())
    means, individuals = {}, {}
    for horizon in data["horizons"]:
        group = [g for g in data["groups"] if g["horizon"] == horizon]
        scores = np.array([g["seed_regrets"] for g in group])
        means[horizon] = group[int(scores.mean(axis=1).argmin())]["ratio_label"]
        for index in scores.argmin(axis=0):
            label = group[int(index)]["ratio_label"]
            individuals[label] = individuals.get(label, 0) + 1
    sigma_x, sigma_theta = world_matrices(torch.device("cpu"))
    _, _, belief_variance, innovation_variance = belief_spectrum(
        sigma_x, sigma_theta, CONFIG["world"]["noise_variance"]
    )
    return {"sum_lambda": float(belief_variance.sum()),
            "sum_v": float(innovation_variance.sum()),
            "mean_minimizing_ratio_by_horizon": means,
            "seed_horizon_minimum_counts": individuals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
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

    summary = subparsers.add_parser("summarize")
    summary.add_argument("--input", type=Path, default=HERE / "data" / "plot_data.json",
                         help="plot data, or a directory of completed training results")
    args = parser.parse_args()

    if args.command == "list":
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
        data_path = consolidate(args.input) if args.input.is_dir() else args.input
        print(json.dumps(summarize(data_path), indent=2))


if __name__ == "__main__":
    main()
