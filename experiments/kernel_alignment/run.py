"""Train scalar-observation kernel alignment and fit distribution-wide kernels.

No special input feature marks the leading scalar zero. Initial parameters are
matched to the original three-channel experiment by folding its observation
indicator into the affine bias *after* the original counter-initialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tpomdp.models.practical import Mamba2RegressionModel, TransformerBlockModel


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "config.json").read_text())

T = CONFIG["sequence_length"]
SEQ = T + 1  # an explicit zero-prior token, followed by T observations
STEPS = CONFIG["training_steps"]
BATCH = CONFIG["batch_size"]
LR = CONFIG["learning_rate"]
GRAD_CLIP = CONFIG["gradient_clip"]
CHECKPOINTS = tuple(CONFIG["checkpoints"])
SEEDS = tuple(CONFIG["paired_seeds"])
LAMBDA = CONFIG["counter_alignment_strength"]
FINAL_EPISODES = CONFIG["evaluation_episodes"]
EVAL_BATCH = CONFIG["evaluation_batch_size"]
PROTOCOL = CONFIG["protocol"]
PUBLICATION_PROFILE = CONFIG["probe"]["publication_profile"]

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


# Only these conditions enter the paper figure. The original development run
# also contained two Transformer initialization diagnostics; they are omitted.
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
    """The deterministic seed namespace used for the paper run."""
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


def verify_oracles() -> dict[str, float | bool]:
    uniform = generate("uniform", 64, 12345)
    uniform_reference = np.cumsum(uniform["observations"], axis=1) / (
        np.arange(1, T + 1) + 1.0
    )[None, :]
    exponential = generate("exponential", 64, 54321)
    exponential_reference = np.empty_like(exponential["posterior"])
    current = np.zeros(64)
    for time in range(T):
        current = (
            EXP_RETENTION * current
            + EXP_GAIN * exponential["observations"][:, time]
        )
        exponential_reference[:, time] = current

    uniform_error = float(np.abs(uniform_reference - uniform["posterior"]).max())
    exponential_error = float(
        np.abs(exponential_reference - exponential["posterior"]).max()
    )
    terminal = bayes_weights("uniform")[-1, 0]
    lag_ten = bayes_weights("exponential")[-1, -11]
    return {
        "uniform_recursion_max_error": uniform_error,
        "exponential_recursion_max_error": exponential_error,
        "uniform_terminal_influence": float(terminal),
        "exponential_lag_ten_influence": float(lag_ten),
        "verified": bool(
            uniform_error < 1e-9
            and exponential_error < 1e-9
            and abs(terminal - 1.0 / (T + 1.0)) < 1e-12
            and abs(lag_ten - EXP_GAIN * EXP_RETENTION**10) < 1e-12
        ),
    }


def build_model(architecture: str, seed: int) -> nn.Module:
    """Build the inherited reference initialization, not a native scalar model."""
    seed_label = "attention" if architecture == "transformer" else "mamba"
    torch.manual_seed(rng_seed("model", seed_label, seed))
    kwargs = dict(CONFIG["models"][architecture])
    kwargs["d_in"] = CONFIG["initialization_reference_input_dimension"]
    if architecture == "transformer":
        return TransformerBlockModel(**kwargs)
    if architecture == "mamba2":
        return Mamba2RegressionModel(**kwargs)
    raise ValueError(f"unknown architecture: {architecture}")


@torch.no_grad()
def build_scalar_model(condition: Condition, seed: int) -> nn.Module:
    """Keep backbone and observation embeddings paired with the old protocol."""
    model = build_model(condition.architecture, seed)
    apply_initialization(model, condition)
    attribute = "emb" if condition.architecture == "transformer" else "input_proj"
    reference = getattr(model, attribute)
    with torch.random.fork_rng(devices=[]):
        scalar = nn.Linear(1, reference.out_features, bias=True)
    scalar.weight.copy_(reference.weight[:, :1])
    scalar.bias.copy_(reference.bias + reference.weight[:, 1])
    setattr(model, attribute, scalar)
    model.d_in = 1
    return model


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


@torch.no_grad()
def mamba_uniform_endpoint(model: Mamba2RegressionModel) -> None:
    """Plant the sparse evidence-plus-count accumulator used in the paper."""
    constants = CONFIG["mamba_counter_alignment"]
    carrier = constants["carrier"]
    dominance = constants["dominance"]
    count_pre = constants["count_pre"] * dominance
    state_pre = constants["state_pre"] * dominance
    gate_pre = constants["gate_pre"] * dominance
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
        carrier / normalized_carrier * dominance
    )
    layer.in_proj.weight[x_start + negative, h_observation] = (
        -carrier / normalized_carrier * dominance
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
def transformer_exponential_endpoint(model: TransformerBlockModel) -> None:
    slope = math.log(EXP_RETENTION)
    for block in model.blocks:
        lag = torch.arange(
            block.attn.p.shape[1],
            dtype=block.attn.p.dtype,
            device=block.attn.p.device,
        )
        block.attn.p.copy_(lag.mul(slope).view(1, -1).expand_as(block.attn.p))


@torch.no_grad()
def apply_initialization(model: nn.Module, condition: Condition) -> None:
    if condition.initialization == "default":
        return
    default = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if condition.architecture == "mamba2":
        mamba_uniform_endpoint(model)
    else:
        transformer_exponential_endpoint(model)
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


def provenance(device: torch.device) -> dict:
    sources = [Path(__file__), HERE / "config.json"]
    sources.extend(sorted((ROOT / "src" / "tpomdp" / "models" / "practical").glob("*.py")))
    return {
        "protocol": PROTOCOL,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "device": str(device),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "initialization": CONFIG["initialization"],
    }


def save_json(path: Path, content: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def output_path(
    directory: Path, condition: Condition, seed: int, steps: int = STEPS
) -> Path:
    suffix = "" if steps == STEPS else f"__steps{steps}"
    return directory / f"{condition.name}__seed{seed}{suffix}.npz"


def train_cell(
    condition: Condition,
    seed: int,
    device: torch.device,
    directory: Path,
    steps: int,
    overwrite: bool,
) -> None:
    path = output_path(directory, condition, seed, steps)
    if path.exists() and not overwrite:
        if not path.with_suffix(".pt").exists() or not path.with_suffix(".json").exists():
            raise RuntimeError(f"incomplete cell; inspect before resuming: {path}")
        with np.load(path) as previous:
            if str(previous["protocol"].item()) != PROTOCOL:
                raise ValueError(f"protocol mismatch in {path}")
        previous_record = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.with_suffix(".pt").read_bytes()).hexdigest() != previous_record["checkpoint_sha256"]:
            raise ValueError(f"checkpoint hash mismatch in {path}")
        if "source_sha256" in previous_record and previous_record["source_sha256"] != provenance(device)["source_sha256"]:
            raise ValueError(f"computation sources changed since {path}; use a new output directory")
        print(f"skip {path.name}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    if any(path.with_suffix(s).exists() for s in (".pt", ".json")) and not overwrite:
        raise RuntimeError(f"untracked checkpoint; inspect before resuming: {path}")
    started = time.perf_counter()
    model = build_scalar_model(condition, seed)
    initial_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.to(device)

    bank = generate(condition.task, FINAL_EPISODES, rng_seed("bank", condition.task, seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    checkpoints = {0: normalized_mse(predict(model, bank["tokens"], device), bank["posterior"])}

    for step in range(1, steps + 1):
        batch = generate(
            condition.task,
            BATCH,
            rng_seed("train", condition.task, seed, step),
        )
        tokens = torch.from_numpy(batch["tokens"]).to(device)
        target = torch.from_numpy(batch["posterior"]).float().to(device)
        loss = ((model(tokens)[:, 1:] - target) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        if step in CHECKPOINTS:
            checkpoints[step] = normalized_mse(
                predict(model, bank["tokens"][:512], device),
                bank["posterior"][:512],
            )

    prediction = predict(model, bank["tokens"], device)
    error = (prediction - bank["posterior"]) ** 2
    checkpoint_steps = np.array(sorted(checkpoints), dtype=np.int64)
    final_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(final_state, path.with_suffix(".pt"))
    torch.save(initial_state, path.with_name(path.stem + "__initial.pt"))
    np.savez_compressed(
        path,
        protocol=np.array(PROTOCOL),
        bayes_kernel=bayes_weights(condition.task)[-1, ::-1],
        prediction_mse_per_time=error.mean(axis=0),
        episode_cumulative_mse=error.sum(axis=1),
        episode_cumulative_bayes_energy=(bank["posterior"] ** 2).sum(axis=1),
        mean_token_mse=np.array(error.mean()),
        cumulative_mse=np.array(error.sum(axis=1).mean()),
        normalized_mse=np.array(normalized_mse(prediction, bank["posterior"])),
        checkpoint_steps=checkpoint_steps,
        checkpoint_normalized_mse=np.array([checkpoints[int(s)] for s in checkpoint_steps]),
        condition=np.array(condition.name),
        task=np.array(condition.task),
        architecture=np.array(condition.architecture),
        initialization=np.array(condition.initialization),
        seed=np.array(seed),
        steps=np.array(steps),
    )
    save_json(path.with_suffix(".json"), {
        **provenance(device), "condition": condition.name, "seed": seed,
        "steps": steps, "normalized_mse": normalized_mse(prediction, bank["posterior"]),
        "wall_seconds": time.perf_counter() - started,
        "checkpoint_sha256": hashlib.sha256(path.with_suffix(".pt").read_bytes()).hexdigest(),
        "training_batch_seed": "rng_seed('train', task, seed, step)",
        "evaluation_bank_seed": rng_seed("bank", condition.task, seed),
    })
    print(
        f"wrote {path.name}: normalized_mse="
        f"{normalized_mse(prediction, bank['posterior']):.6g}"
    )


def experiment_grid() -> list[tuple[Condition, int]]:
    return [(condition, seed) for condition in CONDITIONS for seed in SEEDS]


def fit_kernel(
    features: np.ndarray,
    prediction: np.ndarray,
    validation_features: np.ndarray,
    validation_prediction: np.ndarray,
    *,
    ridge_fraction: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, np.ndarray]:
    """D.1 estimator, without centering, intercept, or affine controls.

    The sign perturbation intervals are conditional on this trained model and
    fixed probe inputs. They are not confidence bands across training seeds.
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
    if ridge_fraction < 0 or bootstrap_replicates < 1:
        raise ValueError("ridge must be nonnegative and bootstrap count positive")
    scale = np.sqrt(np.mean(x * x, axis=0)).clip(1e-12)
    xs = x / scale
    gram = xs.T @ xs
    ridge = ridge_fraction * np.trace(gram) / x.shape[1]
    system = gram + ridge * np.eye(x.shape[1])
    kernel = np.linalg.solve(system, xs.T @ y) / scale
    residual = y - x @ kernel
    validation_residual = yv - xv @ kernel
    # Match D.1's torch.Generator Rademacher sampling. Solve all right-hand
    # sides in a block, with feature order untouched and no residual centering.
    generator = torch.Generator(device="cpu").manual_seed(bootstrap_seed)
    bootstrap = np.empty((bootstrap_replicates, x.shape[1]), dtype=np.float32)
    for start in range(0, bootstrap_replicates, 10):
        count = min(10, bootstrap_replicates - start)
        signs = 2 * torch.randint(0, 2, (len(y), count), generator=generator,
                                  dtype=torch.float64).numpy() - 1
        score = xs.T @ (residual[:, None] * signs)
        perturbation = np.linalg.solve(system, score).T / scale
        bootstrap[start:start + count] = kernel[None, :] + perturbation
    response_operator = np.linalg.solve(system, xs.T).T / scale[None, :]
    standard_error = np.sqrt(np.sum((response_operator * residual[:, None])**2, axis=0))

    def r2(target: np.ndarray, error: np.ndarray) -> float:
        total = np.sum((target - target.mean()) ** 2)
        return float(1.0 - np.sum(error**2) / total) if total > 0 else float("nan")

    return {
        "kernel": kernel,
        "kernel_bootstrap": bootstrap,
        "standard_error": standard_error,
        "kernel_low": np.quantile(bootstrap, .025, axis=0),
        "kernel_high": np.quantile(bootstrap, .975, axis=0),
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
    return rng_seed(CONFIG["probe"]["seed_namespace"], task, seed, split, block_index)


def probe_bank(task: str, seed: int, split: str, episodes: int) -> dict[str, np.ndarray]:
    """Independent 8,192-episode blocks; small is a prefix of large.

    Always generate a complete block before truncation: the task generator's
    random-number consumption depends on its episode count.
    """
    block = CONFIG["probe"]["block_episodes"]
    parts = [generate(task, block, probe_seed(task, seed, split, index))
             for index in range(math.ceil(episodes / block))]
    return {key: np.concatenate([part[key] for part in parts], axis=0)[:episodes]
            for key in ("tokens", "observations", "posterior")}


def probe_path(directory: Path, condition: Condition, seed: int, profile: str) -> Path:
    return directory / "probes" / profile / output_path(directory, condition, seed).name


def probe_cell(condition: Condition, seed: int, device: torch.device, directory: Path, profile: str, overwrite: bool) -> None:
    source = output_path(directory, condition, seed)
    path = probe_path(directory, condition, seed, profile)
    checkpoint = source.with_suffix(".pt")
    if not source.exists() or not checkpoint.exists():
        raise FileNotFoundError(f"train the full cell before probing: {source}")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if path.exists() and not overwrite:
        with np.load(path) as previous:
            if str(previous["protocol"].item()) != PROTOCOL or str(previous["checkpoint_sha256"].item()) != checkpoint_hash:
                raise ValueError(f"stale or incompatible probe in {path}")
        print(f"skip {path}")
        return
    with np.load(source) as trained:
        if str(trained["protocol"].item()) != PROTOCOL or int(trained["steps"].item()) != STEPS:
            raise ValueError(f"probe requires the complete frozen protocol: {source}")
    model = build_scalar_model(condition, seed)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    settings = CONFIG["probe"]
    counts = settings["profiles"][profile]
    fit = probe_bank(condition.task, seed, "fit", counts["episodes"])
    validation = probe_bank(condition.task, seed, "validation", counts["validation_episodes"])
    prediction = predict(model, fit["tokens"], device, terminal_only=True)
    validation_prediction = predict(model, validation["tokens"], device, terminal_only=True)
    # The initial zero has no estimable coefficient. It stays in the model
    # input but is excluded from the 128 stochastic observation features.
    features = fit["observations"]
    validation_features = validation["observations"]
    kwargs = {
        "ridge_fraction": settings["ridge_fraction"],
        "bootstrap_replicates": settings["bootstrap_replicates"],
        "bootstrap_seed": probe_seed(condition.task, seed, "wild", counts["episodes"]),
    }
    result = fit_kernel(features, prediction, validation_features, validation_prediction, **kwargs)
    chronological_bayes = bayes_weights(condition.task)[-1]
    bayes = chronological_bayes[::-1]
    # Use the exact linear oracle under the identical design matrix. Retain
    # chronological arithmetic and reverse only the exported coefficients.
    oracle = fit_kernel(features, features @ chronological_bayes,
                        validation_features, validation_features @ chronological_bayes, **kwargs)
    for key in ("kernel", "kernel_low", "kernel_high", "feature_rms", "standard_error"):
        result[key] = result[key][::-1]
    result["kernel_bootstrap"] = result["kernel_bootstrap"][:, ::-1]
    oracle_kernel = oracle["kernel"][::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result, bayes_kernel=bayes,
                        oracle_fitted_kernel=oracle_kernel,
                        oracle_validation_r2=oracle["validation_r2"],
                        fit_prediction=prediction, validation_prediction=validation_prediction,
                        protocol=np.array(PROTOCOL), condition=np.array(condition.name),
                        seed=np.array(seed), profile=np.array(profile), steps=np.array(STEPS),
                        frozen_reference_profile=np.array(counts["frozen_reference_profile"]),
                        fit_episodes=np.array(counts["episodes"]),
                        validation_episodes=np.array(counts["validation_episodes"]),
                        checkpoint_sha256=np.array(checkpoint_hash))
    save_json(path.with_suffix(".json"), {
        **provenance(device), "condition": condition.name, "seed": seed,
        "profile": profile, **counts,
        "ridge_fraction": settings["ridge_fraction"],
        "bootstrap_replicates": settings["bootstrap_replicates"],
        "fit_block_seeds": [probe_seed(condition.task, seed, "fit", i) for i in range(math.ceil(counts["episodes"] / settings["block_episodes"]))],
        "validation_block_seeds": [probe_seed(condition.task, seed, "validation", i) for i in range(math.ceil(counts["validation_episodes"] / settings["block_episodes"]))],
        "bootstrap_seed": kwargs["bootstrap_seed"],
        "checkpoint_sha256": checkpoint_hash,
        "validation_r2": float(result["validation_r2"]),
        "kernel_relative_l2_error": float(np.linalg.norm(result["kernel"] - bayes) / np.linalg.norm(bayes)),
        "oracle_relative_l2_error": float(np.linalg.norm(oracle_kernel - bayes) / np.linalg.norm(bayes)),
    })
    print(f"wrote {path}: held-out R2={float(result['validation_r2']):.7g}")


def print_prediction_summary(directory: Path) -> None:
    """Report seed-mean errors and the appendix's paired-seed ratio intervals."""
    errors = {}
    for condition in CONDITIONS:
        values = []
        for seed in SEEDS:
            with np.load(output_path(directory, condition, seed)) as result:
                values.append(float(result["normalized_mse"]))
        errors[condition.name] = np.array(values)
    means = {name: values.mean() for name, values in errors.items()}
    # Original appendix recipe: share each seed resample across all conditions
    # and both tasks. These are separate from the plot's pointwise kernel bands.
    indices = np.random.default_rng(20260916).integers(0, len(SEEDS), (2000, len(SEEDS)))
    sampled = {name: values[indices].mean(axis=1) for name, values in errors.items()}

    print(f"Prediction error Q (arithmetic mean over {len(SEEDS)} seeds):")
    for condition in CONDITIONS:
        print(f"  {condition.name}: {means[condition.name]:.6g}")
    print("Ratio intervals: 95% paired-seed bootstrap; 2000 resamples; seed 20260916.")
    mismatch = {}
    for task, worse, better in (
        ("uniform", "mamba2", "transformer"),
        ("exponential", "transformer", "mamba2"),
    ):
        default, preferred, counter = f"{task}_{worse}", f"{task}_{better}", f"{task}_counter_aligned"
        ratio = means[default] / means[preferred]
        sampled_ratio = sampled[default] / sampled[preferred]
        mismatch[task] = ratio, sampled_ratio
        low, high = np.quantile(sampled_ratio, [.025, .975])
        wins = np.count_nonzero(errors[preferred] < errors[default])
        print(f"  {task}: {worse}/{better} = {ratio:.6g}x ({ratio:.1f}x rounded); 95% CI [{low:.2f}, {high:.2f}]")
        print(f"  {task}: default {better} has lower Q in {wins}/{len(SEEDS)} paired seeds")
        counter_ratio = means[counter] / means[default]
        reduction = 100 * (1 - counter_ratio)
        low, high = np.quantile(sampled[counter] / sampled[default], [.025, .975])
        wins = np.count_nonzero(errors[counter] < errors[default])
        print(f"  {task}: counter-aligned {worse} reduces mean Q by {reduction:.1f}%")
        print(f"  {task}: counter/default = {counter_ratio:.3f}; 95% CI [{low:.3f}, {high:.3f}]; lower Q in {wins}/{len(SEEDS)} paired seeds")
    asymmetry = mismatch["exponential"][0] / mismatch["uniform"][0]
    low, high = np.quantile(mismatch["exponential"][1] / mismatch["uniform"][1], [.025, .975])
    print(f"  Exponential/uniform mismatch ratio = {asymmetry:.2f}; 95% CI [{low:.2f}, {high:.2f}]")


def print_probe_summary(directory: Path, profile: str) -> None:
    """Average seedwise diagnostics; do not subtract noise or oracle-fit bias."""
    print(f"Kernel-probe diagnostics ({profile}; means over {len(SEEDS)} seeds):")
    print("  Displayed lags: uniform 1-127; exponential 1-40. No noise or bias correction.")
    for condition in CONDITIONS:
        displayed = slice(1, T if condition.task == "uniform" else 41)
        rows = []
        for seed in SEEDS:
            with np.load(probe_path(directory, condition, seed, profile)) as result:
                bayes = result["bayes_kernel"]
                error = np.abs(result["kernel"] - bayes)
                rows.append((
                    float(result["validation_r2"]),
                    np.linalg.norm(error) / np.linalg.norm(bayes),
                    error[displayed].mean(), error[0],
                    math.sqrt(2 / math.pi) * result["standard_error"][displayed].mean(),
                    np.linalg.norm(result["oracle_fitted_kernel"] - bayes) / np.linalg.norm(bayes),
                ))
        r2, relative_error, displayed_mae, lag_zero_mae, noise_floor, oracle_error = np.mean(rows, axis=0)
        print(f"  {condition.name}: held-out R2={r2:.5f}; all-lag relative kernel error={relative_error:.2%}")
        print(f"    displayed MAE={displayed_mae:.6g}; lag-zero MAE={lag_zero_mae:.6g}")
        print(f"    approximate conditional stochastic floor={noise_floor:.6g}; oracle relative error={oracle_error:.3%}")


def consolidate(directory: Path, destination: Path, profile: str = PUBLICATION_PROFILE) -> None:
    arrays: dict[str, np.ndarray] = {}
    for condition in CONDITIONS:
        rows = []
        bayes = None
        for seed in SEEDS:
            path = probe_path(directory, condition, seed, profile)
            if not path.exists():
                raise FileNotFoundError(f"missing full-run cell: {path}")
            with np.load(path) as result:
                if int(result["steps"].item()) != STEPS:
                    raise ValueError(f"{path} is not a {STEPS}-step paper run")
                if str(result["condition"].item()) != condition.name or int(result["seed"].item()) != seed:
                    raise ValueError(f"cell identity mismatch in {path}")
                if str(result["protocol"].item()) != PROTOCOL or str(result["profile"].item()) != profile:
                    raise ValueError(f"protocol or probe profile disagrees in {path}")
                rows.append(result["kernel"])
                current_bayes = result["bayes_kernel"]
                if bayes is not None and not np.array_equal(bayes, current_bayes):
                    raise ValueError(f"Bayes rows disagree in {path}")
                bayes = current_bayes
        arrays[condition.name] = np.stack(rows)
        arrays[f"{condition.task}_bayes"] = bayes
    arrays["paired_seeds"] = np.array(SEEDS)
    arrays["protocol"] = np.array(PROTOCOL)
    arrays["probe_profile"] = np.array(profile)
    arrays["fit_episodes"] = np.array(CONFIG["probe"]["profiles"][profile]["episodes"])
    arrays["validation_episodes"] = np.array(CONFIG["probe"]["profiles"][profile]["validation_episodes"])
    arrays["frozen_reference_profile"] = np.array(CONFIG["probe"]["profiles"][profile]["frozen_reference_profile"])

    print_prediction_summary(directory)
    print_probe_summary(directory, profile)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    print(f"wrote {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("verify", help="verify both exact Bayes recursions")
    commands.add_parser("list", help="list the 60 independent paper cells")

    train = commands.add_parser("train", help="train all cells, or selected cell indices")
    train.add_argument("--cell", type=int, action="append", help="repeat to select cells")
    train.add_argument("--device", default=None, help="cuda, mps, or cpu")
    train.add_argument("--output", type=Path, default=ROOT / "outputs" / "kernel_alignment")
    train.add_argument("--steps", type=int, default=STEPS)
    train.add_argument("--overwrite", action="store_true")

    probe = commands.add_parser("probe", help="fit fixed-model terminal kernels on independent banks")
    probe.add_argument("--cell", type=int, action="append")
    probe.add_argument("--device", default=None)
    probe.add_argument("--input", type=Path, default=ROOT / "outputs" / "kernel_alignment")
    probe.add_argument("--profile", choices=tuple(CONFIG["probe"]["profiles"]), default=PUBLICATION_PROFILE)
    probe.add_argument("--overwrite", action="store_true")

    combine = commands.add_parser("consolidate", help="make one file accepted by plot.py")
    combine.add_argument("--input", type=Path, default=ROOT / "outputs" / "kernel_alignment")
    combine.add_argument("--profile", choices=tuple(CONFIG["probe"]["profiles"]), default=PUBLICATION_PROFILE)
    combine.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "kernel_alignment" / "plot_data.npz",
    )

    args = parser.parse_args()
    cells = experiment_grid()
    if args.command == "verify":
        result = verify_oracles()
        print(json.dumps(result, indent=2))
        if not result["verified"]:
            raise SystemExit(1)
    elif args.command == "list":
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
            probe_cell(condition, seed, choose_device(args.device), args.input, args.profile, args.overwrite)
    else:
        consolidate(args.input, args.output, args.profile)


if __name__ == "__main__":
    main()
