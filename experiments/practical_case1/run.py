"""Train scalar-observation kernel alignment and fit distribution-wide kernels.

Both architectures use scalar observations and an ordinary leading zero token.
Counter-aligned conditions use the same seeded scalar base. The Transformer
uses rotary positions; both models train with AdamW under a linear-warmup,
cosine-decay schedule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from belief_routing.models.practical import Mamba2RegressionModel, TransformerBlockModel


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "config.json").read_text())

T = CONFIG["sequence_length"]
SEQ = T + 1  # an explicit zero-prior token, followed by T observations
STEPS = CONFIG["training_steps"]
BATCH = CONFIG["batch_size"]
LR = CONFIG["learning_rate"]  # peak of the schedule
OPTIMIZER = CONFIG["optimizer"]
ROPE = CONFIG["transformer_rope"]
GRAD_CLIP = CONFIG["gradient_clip"]
SEEDS = tuple(CONFIG["paired_seeds"])
LAMBDA = CONFIG["counter_alignment_strength"]
FINAL_EPISODES = CONFIG["evaluation_episodes"]
EVAL_BATCH = CONFIG["evaluation_batch_size"]

UNIFORM_NOISE = CONFIG["tasks"]["uniform"]["observation_noise_variance"]
EXP_NOISE = CONFIG["tasks"]["exponential"]["observation_noise_variance"]
EXP_PROCESS = CONFIG["tasks"]["exponential"]["process_noise_variance"]
EXP_RETENTION = CONFIG["tasks"]["exponential"]["retention"]
EXP_GAIN = CONFIG["tasks"]["exponential"]["gain"]


@dataclass(frozen=True)
class Condition:
    name: str
    task: str
    architecture: str
    initialization: str = "default"


CONDITIONS = (
    Condition("uniform_transformer", "uniform", "transformer"),
    Condition("uniform_mamba2", "uniform", "mamba2"),
    Condition("uniform_counter_aligned", "uniform", "mamba2", "counter_aligned"),
    Condition("exponential_transformer", "exponential", "transformer"),
    Condition("exponential_mamba2", "exponential", "mamba2"),
    Condition(
        "exponential_counter_aligned",
        "exponential",
        "transformer",
        "counter_aligned",
    ),
)


def rng_seed(*parts: object) -> int:
    """Map a training stream or model identity to a deterministic seed."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest[:8], 16)


def generate(task: str, episodes: int, seed: int) -> dict[str, np.ndarray]:
    """Generate observations and exact posterior means in float64."""
    rng = np.random.default_rng(seed)
    if task == "uniform":
        theta = rng.standard_normal((episodes, 1))
        observations = theta + rng.normal(
            0.0, math.sqrt(UNIFORM_NOISE), size=(episodes, T)
        )
        posterior = np.cumsum(observations, axis=1) / (
            np.arange(1, T + 1) + 1.0
        )[None, :]
    elif task == "exponential":
        theta = np.empty((episodes, T))
        current = rng.standard_normal(episodes)
        process_noise = rng.normal(
            0.0, math.sqrt(EXP_PROCESS), size=(episodes, T)
        )
        for time in range(T):
            theta[:, time] = current
            current = current + process_noise[:, time]
        observations = theta + rng.normal(
            0.0, math.sqrt(EXP_NOISE), size=(episodes, T)
        )
        posterior = np.empty((episodes, T))
        current = np.zeros(episodes)
        for time in range(T):
            current = EXP_RETENTION * current + EXP_GAIN * observations[:, time]
            posterior[:, time] = current
    else:
        raise ValueError(f"unknown task: {task}")

    tokens = np.zeros((episodes, SEQ, 1), dtype=np.float64)
    tokens[:, 1:, 0] = observations
    return {
        "observations": observations,
        "tokens": tokens.astype(np.float32),
        "posterior": posterior,
    }


def bayes_weights(task: str) -> np.ndarray:
    """Exact linear filtering coefficients at each observation time."""
    weights = np.zeros((T, T))
    for time in range(T):
        if task == "uniform":
            weights[time, : time + 1] = 1.0 / (time + 2.0)
        else:
            source = np.arange(time + 1)
            weights[time, : time + 1] = EXP_GAIN * EXP_RETENTION ** (time - source)
    return weights


def build_model(architecture: str, seed: int) -> nn.Module:
    """Build the scalar random base shared by default/counter pairs."""
    seed_label = "attention" if architecture == "transformer" else "mamba"
    torch.manual_seed(rng_seed("model", seed_label, seed))
    kwargs = dict(CONFIG["models"][architecture])
    if kwargs["d_in"] != 1:
        raise ValueError("kernel alignment requires one-feature construction")
    if architecture == "transformer":
        return TransformerBlockModel(
            **kwargs, rope_theta=ROPE["theta"],
            rope_position_scale=ROPE["position_scale"],
        )
    if architecture == "mamba2":
        kwargs["expand"] = kwargs.pop("d_inner") // kwargs["d_model"]
        return Mamba2RegressionModel(**kwargs)
    raise ValueError(f"unknown architecture: {architecture}")


@torch.no_grad()
def build_scalar_model(condition: Condition, seed: int) -> nn.Module:
    """Apply the fixed initialization intervention to a scalar model."""
    model = build_model(condition.architecture, seed)
    apply_initialization(model, condition)
    if condition.architecture == "transformer" and condition.initialization == "counter_aligned":
        plant_half_slope_ramp(model, condition.task, seed)
    return model


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


@torch.no_grad()
def mamba_uniform_endpoint(model: Mamba2RegressionModel) -> None:
    """Plant the sparse evidence-plus-count accumulator used in the paper."""
    constants = CONFIG["mamba_counter_alignment"]
    carrier = constants["carrier"]
    count_pre = constants["count_pre"]
    state_pre = constants["state_pre"]
    gate_pre = constants["gate_pre"]
    dt = constants["dt"]

    h_observation, h_constant, h_output = 0, 1, 2
    positive, negative, count = 0, 1, 2
    state = 0

    for hidden in (h_observation, h_constant, h_output):
        model.input_proj.weight[hidden].zero_()
        model.input_proj.bias[hidden] = 0.0
    model.input_proj.weight[h_observation, 0] = 1.0
    model.input_proj.bias[h_constant] = carrier

    layer = model.layers[0]
    if (layer.n_heads, layer.headdim, layer.d_state) != (4, 16, 16):
        raise RuntimeError("the counter-aligned circuit requires the paper geometry")
    z_start = 0
    x_start = layer.d_inner
    b_start = 2 * layer.d_inner
    c_start = b_start + layer.d_state
    dt_start = c_start + layer.d_state
    normalized_carrier = math.sqrt(model.input_proj.out_features)

    controlled_rows = [
        z_start + positive,
        z_start + negative,
        z_start + count,
        x_start + positive,
        x_start + negative,
        x_start + count,
        b_start + state,
        c_start + state,
        dt_start,
    ]
    layer.in_proj.weight[controlled_rows] = 0.0
    for channel in (positive, negative, count):
        layer.in_proj.weight[z_start + channel, h_constant] = (
            gate_pre / normalized_carrier
        )
    layer.in_proj.weight[x_start + positive, h_observation] = (
        carrier / normalized_carrier
    )
    layer.in_proj.weight[x_start + negative, h_observation] = (
        -carrier / normalized_carrier
    )
    layer.in_proj.weight[x_start + count, h_constant] = (
        count_pre / normalized_carrier
    )
    layer.in_proj.weight[b_start + state, h_constant] = (
        state_pre / normalized_carrier
    )
    layer.in_proj.weight[c_start + state, h_constant] = (
        state_pre / normalized_carrier
    )

    for channel in (
        positive,
        negative,
        count,
        layer.d_inner + state,
        layer.d_inner + layer.d_state + state,
    ):
        layer.conv1d.weight[channel].zero_()
        layer.conv1d.bias[channel] = 0.0
        layer.conv1d.weight[channel, 0, -1] = 1.0

    target_retention = math.exp(-1.0 / T**2)
    layer.dt_bias[0] = inverse_softplus(dt)
    layer.A_log[0] = math.log(-math.log(target_retention) / dt)
    layer.D[0] = 0.0

    layer.out_proj.weight[:, [positive, negative, count]] = 0.0
    layer.out_proj.weight[h_output, positive] = 1.0
    layer.out_proj.weight[h_output, negative] = -1.0
    model.readout.weight.zero_()
    model.readout.bias.zero_()
    model.readout.weight[0, h_output] = constants["count_pre"] / math.sqrt(2.0)


@torch.no_grad()
def plant_half_slope_ramp(model: TransformerBlockModel, task: str, seed: int) -> None:
    """Counter-aligned Transformer: bias attention half-way toward the exponential kernel.

    The exponential Bayes kernel is a softmax over the logit profile lag * log(retention).
    LAMBDA times that slope is planted in the content-free part of the rotary
    scores. With mu the mean normalized embedding of the task's
    observation tokens, the query and key rows of one rotary band are changed along mu
    only, giving every head the content-free score -a * sin(omega * lag) with
    a * omega = LAMBDA * |log(retention)|. All other directions and parameters keep their
    default values.
    """
    settings = CONFIG["transformer_counter_alignment"]
    bank = generate(task, settings["mean_embedding_episodes"], settings["mean_embedding_seeds"][task][str(seed)])
    tokens = torch.from_numpy(bank["tokens"])
    for block in model.blocks:
        attn = block.attn
        heads, head_dim, band = attn.n_heads, attn.head_dim, settings["rotary_band"]
        omega = attn.theta ** (-2.0 * band / head_dim) / attn.position_scale
        amplitude = LAMBDA * abs(math.log(EXP_RETENTION)) / omega
        size = math.sqrt(amplitude * math.sqrt(head_dim))
        mu = block.norm1(model.emb(tokens))[:, 1:].mean(dim=(0, 1))
        # Query (0, size) and key (size, 0) in the band's plane give -amplitude * sin(omega * lag).
        for weight, (even, odd) in ((attn.Wq.weight, (0.0, size)), (attn.Wk.weight, (size, 0.0))):
            for head in range(heads):
                for row, target in ((head * head_dim + 2 * band, even), (head * head_dim + 2 * band + 1, odd)):
                    weight[row] += (target - weight[row] @ mu) * mu / mu.dot(mu)


@torch.no_grad()
def apply_initialization(model: nn.Module, condition: Condition) -> None:
    """Interpolate Mamba-2 parameters halfway toward a sum/count accumulator."""
    if condition.initialization == "default" or condition.architecture != "mamba2":
        return
    default = {name: value.detach().clone() for name, value in model.state_dict().items()}
    mamba_uniform_endpoint(model)
    endpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(
        {
            name: default[name] + LAMBDA * (endpoint[name] - default[name])
            for name in default
        }
    )


def choose_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict(
    model: nn.Module, tokens: np.ndarray, device: torch.device, *, terminal_only: bool = False
) -> np.ndarray:
    was_training = model.training
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(tokens), EVAL_BATCH):
            batch = torch.from_numpy(tokens[start : start + EVAL_BATCH]).to(device)
            result = model(batch)
            result = result[:, -1] if terminal_only else result[:, 1:]
            output.append(result.cpu().double().numpy())
    model.train(was_training)
    return np.concatenate(output)


def normalized_mse(prediction: np.ndarray, posterior: np.ndarray) -> float:
    error = (prediction - posterior) ** 2
    return float(error.sum(axis=1).mean() / (posterior**2).sum(axis=1).mean())


def output_path(
    directory: Path, condition: Condition, seed: int, steps: int = STEPS
) -> Path:
    suffix = "" if steps == STEPS else f"__steps{steps}"
    return directory / f"{condition.name}__seed{seed}{suffix}.npz"


def train_cell(
    condition: Condition, seed: int, device: torch.device, directory: Path,
    steps: int, overwrite: bool,
) -> None:
    path = output_path(directory, condition, seed, steps)
    if path.exists() and not overwrite:
        if not path.with_suffix(".pt").exists():
            raise RuntimeError(f"missing checkpoint: {path.with_suffix('.pt')}")
        print(f"skip {path.name}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    model = build_scalar_model(condition, seed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=tuple(OPTIMIZER["betas"]),
        weight_decay=OPTIMIZER["weight_decay"],
    )
    warmup = max(1, round(OPTIMIZER["warmup_fraction"] * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: (n + 1) / warmup if n < warmup
        else 0.5 * (1 + math.cos(math.pi * (n - warmup) / max(1, steps - warmup))),
    )
    for step in range(1, steps + 1):
        batch = generate(condition.task, BATCH, rng_seed("train", condition.task, seed, step))
        tokens = torch.from_numpy(batch["tokens"]).to(device)
        target = torch.from_numpy(batch["posterior"]).float().to(device)
        loss = ((model(tokens)[:, 1:] - target) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
    bank = generate(condition.task, FINAL_EPISODES, CONFIG["evaluation_seeds"][condition.task][str(seed)])
    prediction = predict(model, bank["tokens"], device)
    error = normalized_mse(prediction, bank["posterior"])
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()},
               path.with_suffix(".pt"))
    np.savez_compressed(path, normalized_mse=np.array(error),
                        condition=np.array(condition.name), seed=np.array(seed),
                        steps=np.array(steps))
    print(f"wrote {path.name}: normalized_mse={error:.6g}")


def experiment_grid(steps: int = STEPS) -> list[tuple[Condition, int]]:
    budget = CONFIG["training_budget"]
    conditions = CONDITIONS
    seeds = SEEDS
    if steps == budget["steps"]:
        conditions = [c for c in conditions if c.name in budget["conditions"]]
        seeds = budget["paired_seeds"]
    return [(condition, seed) for condition in conditions for seed in seeds]


def fit_kernel(
    features: np.ndarray,
    prediction: np.ndarray,
    validation_features: np.ndarray,
    validation_prediction: np.ndarray,
    *,
    ridge_fraction: float,
) -> dict[str, np.ndarray]:
    """D.1 estimator, without centering, intercept, or affine controls.

    Feature columns and returned coefficients must use the same lag order.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(prediction, dtype=np.float64)
    xv = np.asarray(validation_features, dtype=np.float64)
    yv = np.asarray(validation_prediction, dtype=np.float64)
    if x.ndim != 2 or y.shape != (x.shape[0],) or xv.shape[1:] != x.shape[1:] or yv.shape != (xv.shape[0],):
        raise ValueError("fit_kernel requires feature matrices and scalar prediction vectors")
    if not all(np.isfinite(a).all() for a in (x, y, xv, yv)):
        raise ValueError("non-finite kernel probe input")
    if ridge_fraction < 0:
        raise ValueError("ridge must be nonnegative")
    scale = np.sqrt(np.mean(x * x, axis=0)).clip(1e-12)
    xs = x / scale
    gram = xs.T @ xs
    ridge = ridge_fraction * np.trace(gram) / x.shape[1]
    system = gram + ridge * np.eye(x.shape[1])
    kernel = np.linalg.solve(system, xs.T @ y) / scale
    residual = y - x @ kernel
    validation_residual = yv - xv @ kernel

    def r2(target: np.ndarray, error: np.ndarray) -> float:
        total = np.sum((target - target.mean()) ** 2)
        return float(1.0 - np.sum(error**2) / total) if total > 0 else float("nan")

    return {
        "kernel": kernel,
        "feature_rms": scale,
        "ridge": np.array(ridge),
        "train_r2": np.array(r2(y, residual)),
        "validation_r2": np.array(r2(yv, validation_residual)),
        "train_rmse": np.array(np.sqrt(np.mean(residual**2))),
        "validation_rmse": np.array(np.sqrt(np.mean(validation_residual**2))),
        "residual_mean": np.array(residual.mean()),
        "validation_residual_mean": np.array(validation_residual.mean()),
    }


def probe_seed(task: str, seed: int, split: str, block_index: int) -> int:
    return CONFIG["probe"]["block_seeds"][task][str(seed)][split][block_index]


def probe_bank(task: str, seed: int, split: str, episodes: int) -> dict[str, np.ndarray]:
    """Independent 8,192-episode blocks with configured random seeds.

    Always generate a complete block before truncation: the task generator's
    random-number consumption depends on its episode count.
    """
    block = CONFIG["probe"]["block_episodes"]
    parts = [generate(task, block, probe_seed(task, seed, split, index))
             for index in range(math.ceil(episodes / block))]
    return {key: np.concatenate([part[key] for part in parts], axis=0)[:episodes]
            for key in ("tokens", "observations", "posterior")}


def probe_path(directory: Path, condition: Condition, seed: int, steps: int = STEPS) -> Path:
    return directory / "probes" / output_path(directory, condition, seed, steps).name


def probe_cell(condition: Condition, seed: int, device: torch.device, directory: Path,
               overwrite: bool, steps: int = STEPS) -> None:
    source = output_path(directory, condition, seed, steps)
    path = probe_path(directory, condition, seed, steps)
    checkpoint = source.with_suffix(".pt")
    if not source.exists() or not checkpoint.exists():
        raise FileNotFoundError(f"train the cell before probing: {source}")
    if path.exists() and not overwrite:
        print(f"skip {path}")
        return
    with np.load(source) as trained:
        if int(trained["steps"].item()) != steps:
            raise ValueError(f"training duration disagrees in {source}")
    model = build_scalar_model(condition, seed)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    settings = CONFIG["probe"]
    fit = probe_bank(condition.task, seed, "fit", settings["episodes"])
    validation = probe_bank(condition.task, seed, "validation", settings["validation_episodes"])
    prediction = predict(model, fit["tokens"], device, terminal_only=True)
    validation_prediction = predict(model, validation["tokens"], device, terminal_only=True)
    # The leading zero has no coefficient; use only the stochastic observations.
    result = fit_kernel(fit["observations"], prediction,
                        validation["observations"], validation_prediction,
                        ridge_fraction=settings["ridge_fraction"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, kernel=result["kernel"][::-1],
                        bayes_kernel=bayes_weights(condition.task)[-1, ::-1],
                        validation_r2=result["validation_r2"],
                        condition=np.array(condition.name), seed=np.array(seed),
                        steps=np.array(steps))
    print(f"wrote {path}: held-out R2={float(result['validation_r2']):.7g}")


def summarize(data_path: Path) -> dict:
    """Compute the paper's seed summaries from the plotted kernels and scores."""
    with np.load(data_path) as data:
        summary = {}
        errors = {}
        for condition in CONDITIONS:
            if condition.name not in data:
                continue
            bayes = data[f"{condition.task}_bayes"]
            relative = np.linalg.norm(data[condition.name] - bayes, axis=1) / np.linalg.norm(bayes)
            errors[condition.name] = data[f"{condition.name}_prediction_error"]
            summary[condition.name] = {
                "mean_relative_kernel_error_percent": float(100 * relative.mean()),
                "mean_held_out_r2": float(data[f"{condition.name}_held_out_r2"].mean()),
                "mean_prediction_error": float(errors[condition.name].mean()),
            }
        if "uniform_counter_aligned" in data:
            relative = np.linalg.norm(data["uniform_counter_aligned"] - data["uniform_bayes"], axis=1) / np.linalg.norm(data["uniform_bayes"])
            summary["uniform_counter_aligned"]["median_relative_kernel_error_percent"] = float(100 * np.median(relative))
            summary["uniform_counter_aligned"]["largest_error_seed"] = int(data["paired_seeds"][relative.argmax()])
        for task, worse, better in (("uniform", "mamba2", "transformer"),
                                   ("exponential", "transformer", "mamba2")):
            bad, good = errors[f"{task}_{worse}"], errors[f"{task}_{better}"]
            summary[task] = {
                "error_ratio": float(bad.mean() / good.mean()),
                "paired_wins": int((good < bad).sum()),
                "paired_seeds": len(good),
            }
            if f"{task}_counter_aligned" in errors:
                counter = errors[f"{task}_counter_aligned"]
                summary[task]["counter_alignment_reduction_percent"] = float(100 * (1 - counter.mean() / bad.mean()))
    return summary


def consolidate(directory: Path, destination: Path, steps: int = STEPS) -> None:
    grid = experiment_grid(steps)
    seeds = sorted({seed for _, seed in grid})
    conditions = [c for c in CONDITIONS if any(c == cell[0] for cell in grid)]
    arrays = {"paired_seeds": np.array(seeds)}
    for condition in conditions:
        kernels, prediction_errors, r2 = [], [], []
        for seed in seeds:
            with np.load(probe_path(directory, condition, seed, steps)) as result:
                if int(result["steps"]) != steps or str(result["condition"]) != condition.name or int(result["seed"]) != seed:
                    raise ValueError("probe identity does not match the requested cell")
                kernels.append(result["kernel"])
                r2.append(float(result["validation_r2"]))
                arrays[f"{condition.task}_bayes"] = result["bayes_kernel"]
            with np.load(output_path(directory, condition, seed, steps)) as result:
                prediction_errors.append(float(result["normalized_mse"]))
        arrays[condition.name] = np.stack(kernels)
        arrays[f"{condition.name}_prediction_error"] = np.array(prediction_errors)
        arrays[f"{condition.name}_held_out_r2"] = np.array(r2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    print(json.dumps(summarize(destination), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="list the configured independent cells")
    listing.add_argument("--steps", type=int, default=STEPS)

    train = commands.add_parser("train", help="train all cells, or selected cell indices")
    train.add_argument("--cell", type=int, action="append", help="repeat to select cells")
    train.add_argument("--device", default=None, help="cuda, mps, or cpu")
    train.add_argument("--output", type=Path, default=ROOT / "outputs" / "practical_case1")
    train.add_argument("--steps", type=int, default=STEPS)
    train.add_argument("--overwrite", action="store_true")

    probe = commands.add_parser("probe", help="fit fixed-model terminal kernels on independent banks")
    probe.add_argument("--cell", type=int, action="append")
    probe.add_argument("--device", default=None)
    probe.add_argument("--input", type=Path, default=ROOT / "outputs" / "practical_case1")
    probe.add_argument("--overwrite", action="store_true")
    probe.add_argument("--steps", type=int, default=STEPS)

    summary = commands.add_parser("summarize", help="print the paper statistics from saved data")
    summary.add_argument("--input", type=Path, default=HERE / "data" / "plot_data.npz")
    summary.add_argument("--budget-input", type=Path, default=HERE / "data" / "training_budget.npz")

    combine = commands.add_parser("consolidate", help="make one file accepted by plot.py")
    combine.add_argument("--input", type=Path, default=ROOT / "outputs" / "practical_case1")
    combine.add_argument("--output", type=Path, help="default: INPUT/plot_data.npz, suffixed for non-default --steps")

    combine.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    cells = experiment_grid(args.steps) if args.command != "summarize" else []
    if args.command == "list":
        for index, (condition, seed) in enumerate(cells):
            print(f"{index:2d}  {condition.name:<31} seed={seed}")
    elif args.command == "train":
        selected = args.cell if args.cell is not None else range(len(cells))
        device = choose_device(args.device)
        for index in selected:
            if not 0 <= index < len(cells):
                raise SystemExit(f"cell index must be between 0 and {len(cells) - 1}")
            condition, seed = cells[index]
            train_cell(
                condition,
                seed,
                device,
                args.output,
                args.steps,
                args.overwrite,
            )
    elif args.command == "probe":
        selected = args.cell if args.cell is not None else range(len(cells))
        for index in selected:
            if not 0 <= index < len(cells):
                raise SystemExit(f"cell index must be between 0 and {len(cells) - 1}")
            condition, seed = cells[index]
            probe_cell(condition, seed, choose_device(args.device), args.input, args.overwrite, args.steps)
    elif args.command == "summarize":
        result = summarize(args.input)
        budget = CONFIG["training_budget"]
        result["training_budget"] = dict(steps=budget["steps"], paired_seeds=budget["paired_seeds"], **summarize(args.budget_input))
        print(json.dumps(result, indent=2))
    else:
        suffix = "" if args.steps == STEPS else f"__steps{args.steps}"
        consolidate(args.input, args.output or args.input / f"plot_data{suffix}.npz", args.steps)


if __name__ == "__main__":
    main()
