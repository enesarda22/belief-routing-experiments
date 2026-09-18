"""Train Case-1 models and fit behavioral kernels to their predictions."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tpomdp.models.analytical import Attention, SSM, SSMLayerSpec
from tpomdp.theory import (
    belief_spectrum,
    exponential_kernel,
    optimal_ssm_decays,
    uniform_kernel,
)
from tpomdp.worlds import Case1World


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "config.json").read_text())
KERNEL = json.loads((HERE / "kernel_config.json").read_text())
RUN_CONFIG = {"case1": CONFIG, "kernel_validation": KERNEL}
DEFAULT_ATTENTION_OUTPUT = ROOT / "outputs" / "analytical_case1"
DEFAULT_OUTPUT = ROOT / "outputs" / "analytical_case1_kernels"


@dataclass(frozen=True)
class Cell:
    index: int
    seed: int

    @property
    def stem(self) -> str:
        return f"ssm_T{KERNEL['horizon']}_seed{self.seed}"


def cells() -> list[Cell]:
    return [Cell(index, seed) for index, seed in enumerate(CONFIG["seeds"])]


def set_seed(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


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


def build_ssm(seed: int, device: torch.device) -> SSM:
    set_seed(seed, device)
    model_config = KERNEL["ssm"]
    model = SSM(
        input_dim=5,
        residual_dim=model_config["residual_dim"],
        state_dim=model_config["state_dim"],
        num_heads=model_config["num_heads"],
        layers=(
            SSMLayerSpec(
                convolution_width=model_config["convolution_width"],
                transition="fixed",
                initial_decay=model_config["initial_decay"],
            ),
        ),
        output_dim=1,
    ).to(device)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.zero_()
    return model


def build_attention(context_length: int, device: torch.device) -> Attention:
    model_config = CONFIG["model"]
    return Attention(
        input_dim=5,
        residual_dim=model_config["residual_dim"],
        head_dim=model_config["head_dim"],
        num_heads=model_config["num_heads"],
        context_length=context_length,
        layer_types=("linear",),
        output_dim=1,
        use_position_bias=model_config["use_position_bias"],
    ).to(device)


def paired_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def check_output_config(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "config.json"
    if path.exists() and json.loads(path.read_text()) != RUN_CONFIG:
        raise RuntimeError(f"{output_dir} contains results from another config")
    if not path.exists():
        path.write_text(json.dumps(RUN_CONFIG, indent=2) + "\n")


@torch.no_grad()
def evaluate(model: SSM, world: Case1World) -> float:
    training = CONFIG["training"]
    horizon = KERNEL["horizon"]
    episodes = training["evaluation_episodes"]
    batch_size = max(1, training["evaluation_tokens_per_batch"] // horizon)
    generator = paired_generator(world.sigma_x.device, 20_000 + horizon)
    cumulative_regret = 0.0
    completed = 0
    model.eval()
    while completed < episodes:
        size = min(batch_size, episodes - completed)
        batch = world.sample(size, horizon, generator=generator, with_bayes=True)
        cumulative_regret += float((model(batch.tokens) - batch.bayes).square().sum())
        completed += size
    return cumulative_regret / episodes


def result_paths(output_dir: Path, cell: Cell, steps: int) -> tuple[Path, Path]:
    full_steps = CONFIG["training"]["steps"]
    suffix = "" if steps == full_steps else f"_steps{steps}"
    return (
        output_dir / f"{cell.stem}{suffix}.json",
        output_dir / f"{cell.stem}{suffix}.pt",
    )


def train_cell(
    cell: Cell,
    device: torch.device,
    output_dir: Path,
    steps: int,
    overwrite: bool,
) -> None:
    result_path, checkpoint_path = result_paths(output_dir, cell, steps)
    check_output_config(output_dir)
    if result_path.exists() and checkpoint_path.exists() and not overwrite:
        print(f"skip {cell.index}: {result_path.name}")
        return

    training = CONFIG["training"]
    horizon = KERNEL["horizon"]
    model = build_ssm(cell.seed, device)
    world = make_world(device)
    batch_size = max(
        training["minimum_batch_size"],
        min(training["maximum_batch_size"], training["tokens_per_step"] // horizon),
    )
    generator = paired_generator(device, 10_000 + 10 * horizon + cell.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    report_every = max(1, steps // 10)
    loss_trace: list[dict[str, float | int]] = []

    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch = world.sample(batch_size, horizon, generator=generator)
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
            loss_trace.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "gradient_norm": float(gradient_norm),
                }
            )

    regret = evaluate(model, world)
    elapsed = time.perf_counter() - started
    result = {
        "architecture": "ssm",
        "horizon": horizon,
        "seed": cell.seed,
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": training["learning_rate"],
            "loss_trace": loss_trace,
        },
        "validation": {
            "episodes": training["evaluation_episodes"],
            "cumulative_regret": regret,
        },
        "device": str(device),
        "elapsed_seconds": elapsed,
    }
    torch.save(model.state_dict(), checkpoint_path)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"done {cell.index}: seed={cell.seed} regret={regret:.4f} "
        f"({elapsed:.1f}s)"
    )


def attention_ratio_index() -> int:
    labels = [ratio["label"] for ratio in CONFIG["window_ratios"]]
    return labels.index(KERNEL["attention_ratio_label"])


def attention_runs(attention_output: Path) -> list[tuple[int, int, float, Path]]:
    horizon = KERNEL["horizon"]
    ratio_index = attention_ratio_index()
    runs = []
    for seed in CONFIG["seeds"]:
        stem = f"T{horizon}_r{ratio_index}_seed{seed}"
        result_path = attention_output / f"{stem}.json"
        checkpoint_path = attention_output / f"{stem}.pt"
        if not result_path.exists() or not checkpoint_path.exists():
            raise FileNotFoundError(f"missing attention result or checkpoint: {stem}")
        result = json.loads(result_path.read_text())
        runs.append(
            (
                seed,
                result["cell"]["context_length"],
                result["validation"]["cumulative_regret"],
                checkpoint_path,
            )
        )
    return runs


def ssm_runs(output_dir: Path) -> list[tuple[int, float, Path]]:
    runs = []
    full_steps = CONFIG["training"]["steps"]
    for cell in cells():
        result_path, checkpoint_path = result_paths(output_dir, cell, full_steps)
        if not result_path.exists() or not checkpoint_path.exists():
            raise FileNotFoundError(f"missing SSM result or checkpoint: {cell.stem}")
        result = json.loads(result_path.read_text())
        runs.append(
            (
                cell.seed,
                result["validation"]["cumulative_regret"],
                checkpoint_path,
            )
        )
    return runs


def relative_kernel_error(values: torch.Tensor, target: torch.Tensor) -> float:
    difference = torch.linalg.vector_norm(values - target)
    return float(difference / torch.linalg.vector_norm(target))


def off_diagonal_energy_fraction(values: torch.Tensor) -> float:
    """Fraction of the kernel's squared Frobenius norm off the diagonal."""
    diagonal = torch.diag_embed(torch.diagonal(values, dim1=-2, dim2=-1))
    return float((values - diagonal).square().sum() / values.square().sum())


def selected_models(
    attention_output: Path, output_dir: Path, device: torch.device
) -> tuple[Attention, SSM, int, int, int]:
    """Load the lowest-validation-regret checkpoint for each model class."""
    attention_record = min(attention_runs(attention_output), key=lambda run: run[2])
    ssm_record = min(ssm_runs(output_dir), key=lambda run: run[1])
    attention_seed, context_length, _, attention_checkpoint = attention_record
    ssm_seed, _, ssm_checkpoint = ssm_record

    attention = build_attention(context_length, device)
    attention.load_state_dict(
        torch.load(attention_checkpoint, map_location=device, weights_only=True)
    )
    ssm = build_ssm(ssm_seed, device)
    ssm.load_state_dict(
        torch.load(ssm_checkpoint, map_location=device, weights_only=True)
    )
    attention.eval()
    ssm.eval()
    return attention, ssm, attention_seed, ssm_seed, context_length


@torch.no_grad()
def collect_probe_bank(
    attention: Attention,
    ssm: SSM,
    directions: torch.Tensor,
    episodes: int,
    batch_size: int,
    maximum_lag: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate both checkpoints on one fresh bank and form lagwise score features."""
    world = make_world(torch.device("cpu"))
    generator = paired_generator(torch.device("cpu"), seed)
    feature_count = (maximum_lag + 1) * 4
    features = torch.empty(episodes, feature_count, dtype=torch.float64)
    targets = torch.empty(episodes, 2, dtype=torch.float64)
    basis = directions.to(dtype=torch.float32)

    completed = 0
    while completed < episodes:
        size = min(batch_size, episodes - completed)
        batch = world.sample(size, maximum_lag + 1, generator=generator)
        query = batch.regressors[:, -1] @ basis
        sources = (batch.regressors[:, :-1] @ basis).flip(1)
        observations = batch.observations[:, :-1].flip(1)
        score = torch.einsum(
            "bi,buj,bu->buij", query, sources, observations
        ).reshape(size, feature_count)
        stop = completed + size
        features[completed:stop] = score.double()
        tokens = batch.tokens.to(device)
        targets[completed:stop, 0] = attention(tokens)[:, -1].cpu().double()
        targets[completed:stop, 1] = ssm(tokens)[:, -1].cpu().double()
        completed = stop
        print(f"probe bank: {completed}/{episodes}", flush=True)
    return features, targets


def fit_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    ridge_fraction: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, torch.Tensor | float]:
    """Fit a kernel-only ridge probe, with no intercept or affine controls."""

    # Scale without centering: subtracting a feature mean would add an intercept.
    feature_scale = features.square().mean(dim=0).sqrt().clamp_min(1e-12)
    standardized_features = features / feature_scale
    gram = standardized_features.T @ standardized_features
    ridge = ridge_fraction * float(torch.trace(gram)) / gram.shape[0]
    system = gram + ridge * torch.eye(gram.shape[0], dtype=gram.dtype)
    factor = torch.linalg.cholesky(system)
    standardized_coefficients = torch.cholesky_solve(
        standardized_features.T @ targets, factor
    )
    coefficients = standardized_coefficients / feature_scale[:, None]

    predictions = features @ coefficients
    residuals = targets - predictions
    total = ((targets - targets.mean(dim=0)) ** 2).sum(dim=0)
    r_squared = 1.0 - residuals.square().sum(dim=0) / total

    bootstraps = torch.empty(
        bootstrap_replicates, features.shape[1], 2, dtype=torch.float32
    )
    generator = torch.Generator().manual_seed(bootstrap_seed)
    chunk_size = 10
    for start in range(0, bootstrap_replicates, chunk_size):
        count = min(chunk_size, bootstrap_replicates - start)
        signs = 2 * torch.randint(
            0,
            2,
            (features.shape[0], count),
            generator=generator,
            dtype=torch.float64,
        ) - 1
        weighted_residuals = residuals[:, :, None] * signs[:, None, :]
        scores = torch.einsum(
            "bp,bmr->pmr", standardized_features, weighted_residuals
        ).reshape(features.shape[1], 2 * count)
        standardized_changes = torch.cholesky_solve(scores, factor).reshape(
            features.shape[1], 2, count
        )
        bootstraps[start : start + count] = (
            coefficients[:, :, None]
            + standardized_changes / feature_scale[:, None, None]
        ).permute(2, 0, 1).float()
        print(
            f"probe bootstrap: {start + count}/{bootstrap_replicates}",
            flush=True,
        )

    return {
        "coefficients": coefficients,
        "low": torch.quantile(bootstraps, 0.025, dim=0).double(),
        "high": torch.quantile(bootstraps, 0.975, dim=0).double(),
        "r_squared": r_squared,
        "ridge": ridge,
    }


def probe_r_squared(
    features: torch.Tensor,
    targets: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    """Kernel-only held-out fidelity, relative to the held-out target mean."""
    predictions = features @ coefficients
    total = ((targets - targets.mean(dim=0)) ** 2).sum(dim=0)
    return 1.0 - (targets - predictions).square().sum(dim=0) / total


def probe(attention_output: Path, output_dir: Path, device: torch.device) -> None:
    """Estimate finite-sample behavioral kernels from fresh held-out episodes."""
    if KERNEL["probe"]["regression"] != "kernel_only":
        raise ValueError("the released probe supports only kernel_only regression")
    check_output_config(output_dir)
    data_path = output_dir / "kernel_data.npz"
    summary_path = output_dir / "kernel_summary.json"
    if not data_path.exists() or not summary_path.exists():
        raise FileNotFoundError("run 'summarize' before 'probe'")
    with np.load(data_path) as archive:
        stored = {
            name: archive[name]
            for name in ("lags", "attention_target", "ssm_target", "eigenvectors")
        }

    attention, ssm, attention_seed, ssm_seed, context_length = selected_models(
        attention_output, output_dir, device
    )
    directions = torch.from_numpy(stored["eigenvectors"])
    probe_config = KERNEL["probe"]
    maximum_lag = KERNEL["maximum_lag"]
    features, targets = collect_probe_bank(
        attention,
        ssm,
        directions,
        probe_config["episodes"],
        probe_config["batch_size"],
        maximum_lag,
        probe_config["seed"],
        device,
    )

    fitted = fit_probe(
        features,
        targets,
        probe_config["ridge_fraction"],
        probe_config["bootstrap_replicates"],
        probe_config["seed"] + 1,
    )
    validation_features, validation_targets = collect_probe_bank(
        attention,
        ssm,
        directions,
        probe_config["validation_episodes"],
        probe_config["batch_size"],
        maximum_lag,
        probe_config["seed"] + 2,
        device,
    )
    validation_r_squared = probe_r_squared(
        validation_features,
        validation_targets,
        fitted["coefficients"],
    )
    coefficients = fitted["coefficients"].reshape(maximum_lag + 1, 2, 2, 2)
    low = fitted["low"].reshape(maximum_lag + 1, 2, 2, 2)
    high = fitted["high"].reshape(maximum_lag + 1, 2, 2, 2)

    stored.update(
        probe_lags=np.arange(1, maximum_lag + 1),
        attention_probe_kernel=coefficients[1:, :, :, 0].numpy(),
        ssm_probe_kernel=coefficients[1:, :, :, 1].numpy(),
        attention_probe_low=low[1:, :, :, 0].numpy(),
        attention_probe_high=high[1:, :, :, 0].numpy(),
        ssm_probe_low=low[1:, :, :, 1].numpy(),
        ssm_probe_high=high[1:, :, :, 1].numpy(),
        attention_probe_u0=coefficients[0, :, :, 0].numpy(),
        ssm_probe_u0=coefficients[0, :, :, 1].numpy(),
        probe_r_squared=fitted["r_squared"].numpy(),
        probe_validation_r_squared=validation_r_squared.numpy(),
        probe_ridge=np.array(fitted["ridge"]),
    )
    np.savez_compressed(data_path, **stored)

    probe_positive = torch.stack(
        (coefficients[1:, :, :, 0], coefficients[1:, :, :, 1])
    )
    theoretical = torch.stack(
        (
            torch.from_numpy(stored["attention_target"]),
            torch.from_numpy(stored["ssm_target"]),
        )
    )
    relative_errors = [
        relative_kernel_error(probe_positive[index], theoretical[index])
        for index in range(2)
    ]
    off_diagonal_energy = [
        off_diagonal_energy_fraction(probe_positive[index])
        for index in range(2)
    ]
    r_squared = fitted["r_squared"]
    summary = json.loads(summary_path.read_text())
    summary["attention"] = {
        key: summary["attention"][key]
        for key in ("seed", "context_length", "cumulative_regret", "seed_regrets")
    }
    summary["ssm"] = {
        key: summary["ssm"][key]
        for key in ("seed", "cumulative_regret", "seed_regrets", "optimal_decays")
    }
    summary["behavioral_probe"] = {
        "description": "held-out kernel-only ridge projection, without intercept or affine terms",
        "regression": probe_config["regression"],
        "episodes": probe_config["episodes"],
        "validation_episodes": probe_config["validation_episodes"],
        "sequence_length": maximum_lag + 1,
        "seed": probe_config["seed"],
        "ridge_fraction": probe_config["ridge_fraction"],
        "ridge_strength": fitted["ridge"],
        "bootstrap_replicates": probe_config["bootstrap_replicates"],
        "attention": {
            "checkpoint_seed": attention_seed,
            "context_length": context_length,
            "r_squared": float(r_squared[0]),
            "validation_r_squared": float(validation_r_squared[0]),
            "relative_error_to_theory": relative_errors[0],
            "off_diagonal_energy_fraction": off_diagonal_energy[0],
        },
        "ssm": {
            "checkpoint_seed": ssm_seed,
            "r_squared": float(r_squared[1]),
            "validation_r_squared": float(validation_r_squared[1]),
            "relative_error_to_theory": relative_errors[1],
            "off_diagonal_energy_fraction": off_diagonal_energy[1],
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "config.json").write_text(json.dumps(RUN_CONFIG, indent=2) + "\n")
    print(f"updated {data_path}")
    print(f"updated {summary_path}")


def summarize(attention_output: Path, output_dir: Path) -> None:
    check_output_config(output_dir)
    device = torch.device("cpu")
    attention_records = attention_runs(attention_output)
    ssm_records = ssm_runs(output_dir)
    attention_seed, context_length, attention_regret, _ = min(
        attention_records, key=lambda run: run[2]
    )
    ssm_seed, ssm_regret, _ = min(ssm_records, key=lambda run: run[1])
    maximum_lag = KERNEL["maximum_lag"]
    lags = torch.arange(1, maximum_lag + 1, dtype=torch.int64)
    sigma_x, sigma_theta = world_matrices(device)
    _, directions, _, _ = belief_spectrum(
        sigma_x.double(), sigma_theta.double(), CONFIG["world"]["noise_variance"]
    )

    for _, length, _, _ in attention_records:
        if length != context_length:
            raise ValueError("attention checkpoints disagree on context length")
    attention_target = uniform_kernel(
        lags, context_length, sigma_x.shape[0], dtype=torch.float64
    )
    decays = optimal_ssm_decays(
        KERNEL["horizon"],
        sigma_x.double(),
        sigma_theta.double(),
        CONFIG["world"]["noise_variance"],
    )
    ssm_target = exponential_kernel(lags, decays)

    data_path = output_dir / "kernel_data.npz"
    np.savez_compressed(
        data_path,
        lags=lags.numpy(),
        attention_target=attention_target.numpy(),
        ssm_target=ssm_target.numpy(),
        eigenvectors=directions.numpy(),
    )
    summary = {
        "horizon": KERNEL["horizon"],
        "lags": [1, maximum_lag],
        "selection": "lowest validation cumulative regret",
        "attention": {
            "seed": attention_seed,
            "context_length": context_length,
            "cumulative_regret": attention_regret,
            "seed_regrets": {
                str(seed): regret for seed, _, regret, _ in attention_records
            },
        },
        "ssm": {
            "seed": ssm_seed,
            "cumulative_regret": ssm_regret,
            "seed_regrets": {str(seed): regret for seed, regret, _ in ssm_records},
            "optimal_decays": decays.tolist(),
        },
    }
    summary_path = output_dir / "kernel_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {data_path}")
    print(f"wrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the five fixed-SSM training cells")

    train = commands.add_parser("train", help="train all cells, or selected cell indices")
    train.add_argument("--cell", type=int, action="append", help="repeat to select cells")
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--steps", type=int, default=CONFIG["training"]["steps"])
    train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    train.add_argument("--overwrite", action="store_true")

    combine = commands.add_parser(
        "summarize", help="select seeds and prepare theoretical kernels"
    )
    combine.add_argument("--attention-output", type=Path, default=DEFAULT_ATTENTION_OUTPUT)
    combine.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    behavioral = commands.add_parser(
        "probe", help="estimate behavioral kernels on fresh held-out episodes"
    )
    behavioral.add_argument(
        "--attention-output", type=Path, default=DEFAULT_ATTENTION_OUTPUT
    )
    behavioral.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    behavioral.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    if args.command == "list":
        for cell in cells():
            print(f"{cell.index}  fixed SSM  T={KERNEL['horizon']}  seed={cell.seed}")
    elif args.command == "train":
        all_cells = cells()
        selected = args.cell if args.cell is not None else range(len(all_cells))
        device = torch.device(args.device)
        for index in selected:
            if not 0 <= index < len(all_cells):
                parser.error(f"cell must be between 0 and {len(all_cells) - 1}")
            train_cell(all_cells[index], device, args.output, args.steps, args.overwrite)
    elif args.command == "summarize":
        summarize(args.attention_output, args.output)
    else:
        probe(args.attention_output, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
