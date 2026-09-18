"""Train the content-routing sweeps and rebuild their plot data."""

from __future__ import annotations

import argparse
import copy
import hashlib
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
REPO = HERE.parents[1]

from tpomdp.models.practical.mamba2 import (
    Mamba2Block,
    RMSNorm as MambaRMSNorm,
    chunked_ssd_scan,
)
from tpomdp.models.practical.transformer import (
    TransformerBlockModel,
)
from tpomdp.models.practical import TransformerLinearBlockModel
from tpomdp.models.practical.rope import replace_attention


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
    excess = bernoulli_kl(oracle[mask], prediction[mask]).sum()
    baseline = bernoulli_kl(oracle[mask], 0.5).sum()
    return float(1.0 - excess / baseline)


# ---------------------------------------------------------------------------
# Models


class ReadSelectiveBlock(Mamba2Block):
    """T0W0R1: ordinary writes and fixed transitions, with sharp reads intact."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        heads, head_dim = self.n_heads, self.headdim
        state, groups = self.d_state, self.ngroups
        projected = self.in_proj(x)
        z, x_inner, B, C, _ = torch.split(
            projected,
            [self.d_inner, self.d_inner, groups * state, groups * state, heads],
            dim=-1,
        )
        conv_input = torch.cat([x_inner, B, C], dim=-1).transpose(1, 2)
        conv_raw = self.conv1d(conv_input)[:, :, :length].transpose(1, 2)
        conv_sharp = F.silu(conv_raw)
        x_sharp, _, C_sharp = torch.split(
            conv_sharp, [self.d_inner, groups * state, groups * state], dim=-1)
        x_raw, B_raw, _ = torch.split(
            conv_raw, [self.d_inner, groups * state, groups * state], dim=-1)

        x_skip = x_sharp
        x_write = x_raw / 2
        B, C = B_raw / 2, C_sharp
        dt_fixed = F.softplus(self.dt_bias).view(1, 1, heads).expand(batch, length, heads)

        B = B.view(batch, length, groups, state).repeat_interleave(heads // groups, dim=2)
        C = C.view(batch, length, groups, state).repeat_interleave(heads // groups, dim=2)
        x_write_heads = x_write.view(batch, length, heads, head_dim)
        x_skip_heads = x_skip.view(batch, length, heads, head_dim)
        log_a = dt_fixed * (-torch.exp(self.A_log)).view(1, 1, heads)
        value = dt_fixed.unsqueeze(-1) * x_write_heads
        if self.chunk_size < length:
            output = chunked_ssd_scan(log_a, value, B, C, self.chunk_size)
        else:
            log_g = log_a.cumsum(dim=1)
            log_diff = log_g.unsqueeze(2) - log_g.unsqueeze(1)
            causal = torch.tril(torch.ones(
                length, length, device=x.device, dtype=torch.bool)).view(1, length, length, 1)
            weight = log_diff.masked_fill(~causal, float("-inf")).exp()
            BC = torch.einsum("bthN,bshN->btsh", C, B)
            output = torch.einsum("btsh,bshp->bthp", weight * BC, value)
        skip = self.D.view(1, 1, heads, 1) * x_skip_heads
        output = (output + skip).reshape(batch, length, self.d_inner)
        output = output * F.silu(z)
        return self.out_proj(self.norm(output))


class MambaStack(nn.Module):
    def __init__(self, d_in: int, d_state: int, d_conv: int, full: bool,
                 spec: dict, d_out: int):
        super().__init__()
        d_model = int(spec["d_model"])
        depth = int(spec["layers"])
        self.inp = nn.Linear(d_in, d_model, bias=True)
        self.pre = nn.ModuleList([MambaRMSNorm(d_model) for _ in range(depth)])
        block = Mamba2Block if full else ReadSelectiveBlock
        self.blocks = nn.ModuleList([
            block(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2,
                headdim=int(spec["head_dimension"]), ngroups=1,
                chunk_size=int(spec["chunk_size"]),
            ) for _ in range(depth)
        ])
        self.norm_out = MambaRMSNorm(d_model)
        self.readout = nn.Linear(d_model, d_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.inp(tokens)
        for norm, block in zip(self.pre, self.blocks):
            hidden = hidden + block(norm(hidden))
        return self.readout(self.norm_out(hidden))


def build_transformer(mechanism: str, context: int, width: int, d_in: int,
                      d_out: int, spec: dict) -> nn.Module:
    kwargs = dict(d_model=width, n_heads=int(spec["heads"]), L=context,
                  d_hidden=4 * width, n_layers=int(spec["layers"]),
                  d_in=d_in, d_out=d_out)
    if mechanism == "softmax":
        return TransformerBlockModel(**kwargs)
    if mechanism == "linear":
        return TransformerLinearBlockModel(norm="one", **kwargs)
    raise ValueError(mechanism)


def _portable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().contiguous().clone()
            for name, value in model.state_dict().items()}


def transformer_mechanism_model(cell: dict, d_in: int, cfg: dict,
                                device: torch.device) -> nn.Module:
    spec = cfg["mechanism_heatmaps"]["transformer"]
    torch.manual_seed(cell["initialization"])
    master = _portable_state(build_transformer(
        "softmax", cell["L"], cell["Hd"], d_in, 1 + cfg["task"]["arms"], spec))
    torch.manual_seed(cell["initialization"])
    model = build_transformer(
        cell["mechanism"], cell["L"], cell["Hd"], d_in,
        1 + cfg["task"]["arms"], spec).to(device)
    model.load_state_dict(master, strict=True)
    torch.manual_seed(cell["initialization"])
    replace_attention(model, **cfg["transformer_training"]["rope"])
    return model


def _projection_slices(d_inner: int, d_state: int, n_heads: int) -> dict[str, slice]:
    return {
        "z": slice(0, d_inner),
        "x": slice(d_inner, 2 * d_inner),
        "B": slice(2 * d_inner, 2 * d_inner + d_state),
        "C": slice(2 * d_inner + d_state, 2 * d_inner + 2 * d_state),
        "dt": slice(2 * d_inner + 2 * d_state,
                    2 * d_inner + 2 * d_state + n_heads),
    }


def _nested_mamba_state(source: dict[str, torch.Tensor], target: dict[str, torch.Tensor],
                        d_state: int, max_state: int, spec: dict) -> dict[str, torch.Tensor]:
    d_inner = int(spec["d_inner"])
    n_heads = d_inner // int(spec["head_dimension"])
    source_proj = _projection_slices(d_inner, max_state, n_heads)
    result = {}
    for name, template in target.items():
        if name.endswith("conv1d.weight"):
            value = torch.zeros_like(template)
            value[:, 0, -1] = 1.0
            result[name] = value.contiguous()
        elif name.endswith("conv1d.bias"):
            result[name] = torch.zeros_like(template)
        elif name.endswith("in_proj.weight"):
            pieces = []
            for part in ("z", "x", "B", "C", "dt"):
                rows = source[name][source_proj[part]]
                if part in ("B", "C"):
                    rows = rows[:d_state]
                pieces.append(rows)
            result[name] = torch.cat(pieces).clone().contiguous()
        else:
            if name not in source or source[name].shape != template.shape:
                raise RuntimeError(f"cannot nest Mamba tensor {name}")
            result[name] = source[name].clone().contiguous()
    return result


def mamba_master(cell: dict, d_in: int, cfg: dict,
                 spec: dict) -> dict[str, torch.Tensor]:
    """Nest state channels in a shared master; convolutions start at identity."""
    d_state = max(1, cell["Hd"] // int(spec["d_inner"]))
    max_state = int(spec["nested_initialization_from_d_state"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cell["initialization"])
        canonical_model = MambaStack(
            d_in, max_state, 1, True, spec, 1 + cfg["task"]["arms"])
        with torch.no_grad():
            generator = torch.Generator().manual_seed(
                int(spec["A_log_seed_base"]) + cell["initialization"])
            canonical_model.blocks[0].A_log.copy_(torch.log(
                1.0 + 15.0 * torch.rand(canonical_model.blocks[0].n_heads,
                                        generator=generator)))
            a_log = math.log(0.002)
            dt = -math.log(float(spec["layer2_initial_retention"])) / math.exp(a_log)
            canonical_model.blocks[1].dt_bias.fill_(math.log(math.expm1(dt)))
            canonical_model.blocks[1].A_log.fill_(a_log)
            block = canonical_model.blocks[1]
            lo = 2 * block.d_inner + 2 * block.ngroups * block.d_state
            block.in_proj.weight[lo:lo + block.n_heads].zero_()
        canonical = _portable_state(canonical_model)
        target = _portable_state(MambaStack(
            d_in, d_state, cell["d_conv"], True, spec, 1 + cfg["task"]["arms"]))
    return _nested_mamba_state(canonical, target, d_state, max_state, spec)


def mamba_model(cell: dict, d_in: int, cfg: dict,
                spec: dict, device: torch.device) -> nn.Module:
    model = MambaStack(
        d_in, max(1, cell["Hd"] // int(spec["d_inner"])), cell["d_conv"],
        cell["mechanism"] == "T1W1R1", spec, 1 + cfg["task"]["arms"],
    )
    state = mamba_master(cell, d_in, cfg, spec)
    if cell["Hd"] < 128:
        # Below Hd=128, d_state stays 1 and we take unrescaled inner-channel prefixes.
        inner, heads = cell["Hd"], cell["Hd"] // 8
        blocks = []
        for _ in model.blocks:
            block = Mamba2Block(d_model=inner // 2, d_state=1, d_conv=1,
                                expand=2, headdim=8, ngroups=1, chunk_size=32)
            block.d_model = 64
            block.in_proj = nn.Linear(64, 2 * inner + 2 + heads, bias=False)
            block.out_proj = nn.Linear(inner, 64, bias=False)
            blocks.append(block)
        model.blocks = nn.ModuleList(blocks)
        for name, value in state.items():
            if name.endswith("in_proj.weight"):
                value = torch.cat([value[:inner], value[128:128 + inner],
                                   value[256:258], value[258:258 + heads]])
            elif name.endswith(("conv1d.weight", "conv1d.bias")):
                value = torch.cat([value[:inner], value[128:130]])
            elif name.endswith(("A_log", "dt_bias", ".D")):
                value = value[:heads]
            elif name.startswith("blocks.") and name.endswith("norm.weight"):
                value = value[:inner]
            elif name.endswith("out_proj.weight"):
                value = value[:, :inner]
            state[name] = value.clone().contiguous()
    model.load_state_dict(state, strict=True)
    return model.to(device)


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
                                         "mechanism": "T1W1R1",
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
                   cfg: dict, length: int | None = None) -> dict:
    r_arms = int(cfg["task"]["arms"])
    length = int(length or cfg["task"]["sequence_length"])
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
    torch.manual_seed(cell["initialization"])
    if cell["family"] == "transformer":
        # The frozen scaling adapter deliberately uses the same two-build,
        # softmax-master initialization as the mechanism heatmaps.
        return transformer_mechanism_model(cell, d_in, cfg, device)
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


def train(study: str, index: int, cell: dict, cfg: dict, device: torch.device) -> dict:
    """The retained, unchanged Mamba training/checkpoint-selection protocol."""
    if study == "transformer_mechanisms" or cell.get("family") == "transformer":
        raise ValueError("RoPE Transformers use train_transformer_group")
    configure_float32()
    shared = cfg["shared_training"]
    if study == "resource_scaling":
        spec = cfg["resource_scaling"]
        R = cell["R"]
        bank_seed = int(spec["validation_seed_base"]) + R - 32
        train_seed = lambda step: int(cell["stream_base"]) + step
        eval_chunk = 16
    else:
        spec = cfg["mechanism_heatmaps"]["mamba2"]
        bank_seed = int(cfg["mechanism_heatmaps"]["validation_seed"])
        train_seed = lambda step: int(cell["stream_base"]) + step
        eval_chunk = 16
    steps, checkpoints = int(spec["steps"]), spec["checkpoints"]

    bank = _task_for_cell(
        study, cell, int(shared["validation_episodes"]), bank_seed, cfg)
    oracle = exact_beta_filter(bank)
    model = _model_for_cell(study, cell, bank["tokens"].shape[-1], cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cell["lr"])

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
        if step <= int(shared["source_key_auxiliary_loss_until"]):
            loss = loss + float(shared["source_key_auxiliary_weight"]) * F.cross_entropy(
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

    complete = divergence is None and len(validation) == len(checkpoints)
    # The retained Mamba protocol keeps finite checkpoints before divergence.
    score = max(validation.values()) if validation else None
    return {
        "study": study, "index": index, "cell": cell,
        "status": "finite" if complete else "diverged",
        "divergence": divergence, "steps": steps,
        "validation": validation, "score": score,
    }


# RoPE follows one fixed schedule for every candidate: 6k updates at L256,
# then exact Adam/RNG continuation for 6k updates at each native target L.
# Earlier checkpoints are evidence only; they never choose the displayed model.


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
    """Restore all training state, leaving the target's native window intact."""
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


def transformer_bank_spec(kind: str, cell: dict, cfg: dict) -> dict:
    training = cfg["transformer_training"]
    R = cell.get("R", cfg["mechanism_heatmaps"]["transformer"]["candidate_keys"])
    episodes = (cfg["shared_training"]["validation_episodes"] if kind == "selection"
                else training["fresh_episodes"])
    return {"seed": training[f"{kind}_seed_base"] + R - 32,
            "episodes": episodes}


def evaluate_transformer(model, bank: dict, oracle: np.ndarray,
                         device: torch.device, episode_vectors: bool = False) -> dict:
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
    result = {"score": float(1.0 - excess.sum() / denominator.sum()),
              "episodes": len(excess), "excess_kl_sum": float(excess.sum()),
              "baseline_kl_sum": float(denominator.sum())}
    if episode_vectors:
        result.update(excess_kl_by_episode=excess.tolist(),
                      baseline_kl_by_episode=denominator.tolist())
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
    if step <= int(shared["source_key_auxiliary_loss_until"]):
        loss = loss + float(shared["source_key_auxiliary_weight"]) * F.cross_entropy(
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
    """Train one shared parent and all native-context children; never retry."""
    configure_float32()
    directory.mkdir(parents=True, exist_ok=False)
    training = cfg["transformer_training"]
    parent_step, final_step = training["parent_step"], training["steps"]
    parent_context = training["parent_context"]
    contexts = (cfg["mechanism_heatmaps"]["transformer"]["context_lengths"]
                if study == "transformer_mechanisms" else [cell["L"]])
    selection_spec = transformer_bank_spec("selection", cell, cfg)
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
            record["parent_sha256"] = hashlib.sha256(
                (directory / record["parent_checkpoint"]).read_bytes()).hexdigest()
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
                fresh_spec = transformer_bank_spec("fresh", cell, cfg)
                fresh_bank = _task_for_cell(study, cell, fresh_spec["episodes"],
                                            fresh_spec["seed"], cfg)
                record["fresh_final"] = evaluate_transformer(
                    model, fresh_bank, exact_beta_filter(fresh_bank), device,
                    episode_vectors=True)
                record["fresh_final"].update(fresh_spec)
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


def run_one(args: argparse.Namespace) -> None:
    cfg = load_config()
    cells = experiment_grid(args.study, cfg)
    if not 0 <= args.index < len(cells):
        raise SystemExit(f"index must be in 0..{len(cells) - 1}")
    destination = result_path(args.out, args.study, args.index)
    if destination.exists():
        print(destination)
        return
    cell = cells[args.index]
    if args.study == "transformer_mechanisms" or cell.get("family") == "transformer":
        result = train_transformer_group(args.study, args.index, cell, cfg,
                                         device_from_name(args.device),
                                         destination.with_suffix(""))
    else:
        result = train(args.study, args.index, cell, cfg, device_from_name(args.device))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(destination)


# ---------------------------------------------------------------------------
# Aggregation and smoke test


def _load_results(root: pathlib.Path, study: str, cfg: dict) -> list[dict]:
    records = []
    for index, cell in enumerate(experiment_grid(study, cfg)):
        path = result_path(root, study, index)
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        record = json.loads(path.read_text())
        if record.get("cell") != cell or record.get("study") != study:
            raise SystemExit(f"result does not match experiment grid: {path}")
        if study == "transformer_mechanisms" or cell.get("family") == "transformer":
            contexts = (cfg["mechanism_heatmaps"]["transformer"]["context_lengths"]
                        if study == "transformer_mechanisms" else [cell["L"]])
            if (record.get("config") != cfg or
                    [child["cell"]["L"] for child in record["children"]] != contexts):
                raise SystemExit(f"incomplete or different RoPE protocol: {path}")
            for child in record["children"]:
                if child["cell"] != dict(cell, L=child["cell"]["L"]):
                    raise SystemExit(f"child does not match its candidate: {path}")
                if child["status"] not in ("complete", "failed", "blocked_parent"):
                    raise SystemExit(f"nonterminal RoPE branch: {path}")
                if child["status"] == "complete":
                    audit_transformer_endpoint(child, cfg)
                elif child.get("score") is not None:
                    raise SystemExit(f"failed branch is marked eligible: {path}")
            records.extend(record["children"])
        else:
            records.append(record)
    return records


def audit_transformer_endpoint(record: dict, cfg: dict) -> None:
    training = cfg["transformer_training"]
    final = training["steps"]
    fresh = record["fresh_final"]
    expected_bank = transformer_bank_spec("fresh", record["cell"], cfg)
    if (record["global_step"] != final or record["score"] != record["validation"][str(final)]
            or record["selection_bank"] != transformer_bank_spec("selection", record["cell"], cfg)
            or any(fresh[key] != value for key, value in expected_bank.items())):
        raise ValueError("wrong RoPE endpoint or evaluation bank")
    excess = np.asarray(fresh["excess_kl_by_episode"], dtype=np.float64)
    denominator = np.asarray(fresh["baseline_kl_by_episode"], dtype=np.float64)
    if (excess.shape != (expected_bank["episodes"],) or excess.shape != denominator.shape
            or not np.isfinite(excess).all() or not np.isfinite(denominator).all()
            or np.any(excess < 0) or np.any(denominator <= 0)
            or not math.isfinite(record["score"])):
        raise ValueError("invalid final endpoint or fresh episode vectors")
    if (not math.isclose(fresh["score"], 1 - excess.sum() / denominator.sum(), abs_tol=1e-12)
            or not math.isclose(fresh["excess_kl_sum"], excess.sum(), rel_tol=1e-12)
            or not math.isclose(fresh["baseline_kl_sum"], denominator.sum(), rel_tol=1e-12)):
        raise ValueError("fresh score does not reconstruct from its episode vectors")


def select_transformer(records: list[dict]) -> dict | None:
    """Select final validation only. Fresh scores must not affect this choice."""
    eligible = [record for record in records if record["status"] == "complete"]
    if any(not math.isfinite(record["score"]) for record in eligible):
        raise ValueError("complete candidate lacks a finite final validation score")
    return min(eligible, key=lambda record: (-record["score"], record["cell"]["seed"],
                                            record["cell"]["lr"]), default=None)


def _winner_detail(record: dict | None) -> dict | None:
    if record is None:
        return None
    fresh = record["fresh_final"]
    excess = np.asarray(fresh["excess_kl_by_episode"])
    denominator = np.asarray(fresh["baseline_kl_by_episode"])
    # Delta-method episode uncertainty, conditional on the selected weights.
    ratio = excess.sum() / denominator.sum()
    influence = excess - ratio * denominator
    se = float(influence.std(ddof=1) / np.sqrt(len(influence)) / denominator.mean())
    return {"cell": record["cell"], "selection_score": record["score"],
            "fresh_score": fresh["score"], "fresh_episode_standard_error": se,
            "fresh_episode_ci95": [1 - (ratio + 1.96 * se), 1 - (ratio - 1.96 * se)]}


def transformer_pixel(records: list[dict], cfg: dict) -> dict:
    per_seed = []
    for seed in range(len(cfg["transformer_training"]["paired_seeds"])):
        selected = select_transformer([r for r in records if r["cell"]["seed"] == seed])
        per_seed.append({"seed": seed, "winner": _winner_detail(selected)})
    scores = [row["winner"]["fresh_score"] for row in per_seed if row["winner"] is not None]
    complete = len(scores) == len(per_seed)
    return {"winner": _winner_detail(select_transformer(records)), "per_seed": per_seed,
            "seed_mean": float(np.mean(scores)) if complete else None,
            "seed_std": float(np.std(scores, ddof=1)) if complete else None,
            "seed_range": [min(scores), max(scores)] if complete else None,
            "missing_seeds": [row["seed"] for row in per_seed if row["winner"] is None],
            "failed_candidates": sum(r["status"] != "complete" for r in records)}


def transformer_frontier(pixels: list[dict], threshold: float, seed: int | None = None) -> dict:
    """Smallest validation-passing width; fresh confirms but never selects it."""
    pixels = sorted(pixels, key=lambda pixel: pixel["Hd"])
    def winner(pixel):
        return pixel["winner"] if seed is None else pixel["per_seed"][seed]["winner"]
    selected = next((pixel for pixel in pixels if winner(pixel) is not None
                     and winner(pixel)["selection_score"] >= threshold), None)
    unavailable = [pixel["Hd"] for pixel in pixels if winner(pixel) is None]
    detail = winner(selected) if selected else None
    return {"width": selected["Hd"] if selected else None, "winner": detail,
            "fresh_confirmed": detail["fresh_score"] >= threshold if detail else None,
            "floor_censored": selected is not None and selected is pixels[0],
            "ceiling_censored": selected is None and not unavailable,
            "unavailable_widths": unavailable,
            "unavailable_below_selected": [width for width in unavailable
                                             if selected and width < selected["Hd"]]}


def summarize(results_root: pathlib.Path, output: pathlib.Path) -> None:
    cfg = load_config()
    tf_records = _load_results(results_root, "transformer_mechanisms", cfg)
    mam_records = _load_results(results_root, "mamba_mechanisms", cfg)
    scale_records = _load_results(results_root, "resource_scaling", cfg)

    tf = cfg["mechanism_heatmaps"]["transformer"]
    mam = cfg["mechanism_heatmaps"]["mamba2"]
    heatmaps = {}
    for name, records, spec, xs, ys, mechanisms in (
        ("transformer", tf_records, tf, tf["context_lengths"], tf["Hd"], tf["mechanisms"]),
        ("mamba2", mam_records, mam, mam["d_conv"], mam["Hd"], mam["mechanisms"]),
    ):
        grouped = defaultdict(list)
        for record in records:
            cell = record["cell"]
            x = cell["L"] if name == "transformer" else cell["d_conv"]
            grouped[(cell["mechanism"], cell["Hd"], x)].append(record)
        if name == "mamba2":
            series = {mechanism: [[max((r["score"] for r in grouped[(mechanism, y, x)]
                                       if r["score"] is not None), default=None) for x in xs]
                                  for y in ys] for mechanism in mechanisms}
            heatmaps[name] = {"x": xs, "y": ys, "series": series,
                              "opportunities_per_cell": len(spec["paired_seeds"])
                              * len(spec["learning_rates"]) * len(spec["checkpoints"])}
        else:
            pixels = {key: transformer_pixel(group, cfg) for key, group in grouped.items()}
            def matrix(mechanism, field, seed=None):
                rows = []
                for y in ys:
                    row = []
                    for x in xs:
                        pixel = pixels[(mechanism, y, x)]
                        winner = (pixel["winner"] if seed is None
                                  else pixel["per_seed"][seed]["winner"])
                        row.append(winner[field] if winner else None)
                    rows.append(row)
                return rows
            heatmaps[name] = {
                "x": xs, "y": ys,
                "opportunities_per_cell": len(cfg["transformer_training"]["paired_seeds"])
                * len(cfg["transformer_training"]["learning_rates"]),
                "series": {m: matrix(m, "fresh_score") for m in mechanisms},
                "selection_series": {m: matrix(m, "selection_score") for m in mechanisms},
                "per_seed_series": {m: {str(seed): matrix(m, "fresh_score", seed)
                                        for seed in range(3)} for m in mechanisms},
                "pixels": [{"mechanism": m, "Hd": y, "L": x, **pixels[(m, y, x)]}
                           for m in mechanisms for y in ys for x in xs],
            }

    scaling = cfg["resource_scaling"]
    grouped = defaultdict(list)
    for record in scale_records:
        cell = record["cell"]
        grouped[(cell["family"], cell["R"], cell["Hd"])].append(record)
    frontier = {"transformer": [], "mamba2": []}
    frontier_score = {"transformer": [], "mamba2": []}
    tf_frontiers, tf_pixels, tf_selection = [], [], []
    for family in frontier:
        family_spec = scaling[family]
        for R in scaling["candidate_keys"]:
            candidates = list(family_spec["Hd"])
            if family == "mamba2" and R in (8, 16):
                candidates = family_spec["small_inner_Hd"] + candidates
            if family == "transformer":
                pixels = [{"R": R, "Hd": Hd,
                           **transformer_pixel(grouped[(family, R, Hd)], cfg)}
                          for Hd in candidates]
                capability = transformer_frontier(pixels, cfg["metric"]["success_threshold"])
                tf_frontiers.append({"R": R, "capability": capability,
                                     "per_seed": [{"seed": seed, **transformer_frontier(
                                         pixels, cfg["metric"]["success_threshold"], seed)}
                                                  for seed in range(3)]})
                tf_pixels.extend(pixels)
                frontier[family].append(capability["width"])
                winner = capability["winner"]
                frontier_score[family].append(winner["fresh_score"] if winner else None)
                tf_selection.append(winner["selection_score"] if winner else None)
                continue
            maxima = {Hd: max((r["score"] for r in grouped[(family, R, Hd)]
                               if r["score"] is not None), default=-math.inf)
                      for Hd in candidates}
            solved = [Hd for Hd in candidates
                      if maxima[Hd] >= cfg["metric"]["success_threshold"]]
            if not solved:
                raise SystemExit(f"no successful {family} resource at R={R}")
            chosen = min(solved)
            frontier[family].append(chosen)
            frontier_score[family].append(maxima[chosen])

    document = {
        "metric": cfg["metric"]["name"],
        "capability_statistic": "RoPE: final validation selects, independent fresh scores display; Mamba: maximum finite validation over its older training menu",
        "mechanisms": heatmaps,
        "resource_scaling": {
            "success_threshold": cfg["metric"]["success_threshold"],
            "R": scaling["candidate_keys"],
            "transformer_Hd": frontier["transformer"],
            "mamba2_Hd": frontier["mamba2"],
            "transformer_score": frontier_score["transformer"],
            "transformer_selection_score": tf_selection,
            "mamba2_score": frontier_score["mamba2"],
            "opportunities_per_cell": {"transformer": 24, "mamba2": 168},
            "transformer_frontiers": tf_frontiers,
            "transformer_pixels": tf_pixels,
            "protocol_note": "RoPE and retained Mamba use different training/selection protocols; this is not a matched training-efficiency comparison",
            "log_reference": [frontier["transformer"][0] * math.log2(R)
                              / math.log2(scaling["candidate_keys"][0])
                              if frontier["transformer"][0] is not None else None
                              for R in scaling["candidate_keys"]],
            "linear_reference": [frontier["mamba2"][0] * R
                                 / scaling["candidate_keys"][0]
                                 for R in scaling["candidate_keys"]],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(output)


def smoke(output: pathlib.Path) -> None:
    configure_float32()
    cfg = load_config()
    r_arms, r_key, length = cfg["task"]["arms"], 8, 16
    staggered = generate_staggered(2, 7, r_arms, r_key, length, cfg)
    oracle = exact_beta_filter(staggered)
    spans = staggered_spans(r_arms, r_key, cfg)
    written_arm = staggered["tokens"][:, 1:, spans["w_arm"][0]:spans["w_arm"][1]].argmax(-1)

    cell = {"L": 16, "Hd": 4, "initialization": 11}
    softmax = transformer_mechanism_model(dict(cell, mechanism="softmax"),
                                          staggered["tokens"].shape[-1], cfg,
                                          torch.device("cpu"))
    linear = transformer_mechanism_model(dict(cell, mechanism="linear"),
                                         staggered["tokens"].shape[-1], cfg,
                                         torch.device("cpu"))

    mam_spec = cfg["mechanism_heatmaps"]["mamba2"]
    read_selective = MambaStack(staggered["tokens"].shape[-1], 1, 1, False,
                                    mam_spec, 1 + r_arms)
    full = MambaStack(staggered["tokens"].shape[-1], 1, 1, True,
                          mam_spec, 1 + r_arms)
    full.load_state_dict(read_selective.state_dict(), strict=True)
    narrow_cell = next(cell for cell in experiment_grid("resource_scaling", cfg)
                       if cell["family"] == "mamba2" and cell["Hd"] == 8)
    narrow = _model_for_cell("resource_scaling", narrow_cell,
                             staggered["tokens"].shape[-1], cfg, torch.device("cpu"))

    finite = {}
    for name, model, data in (("linear", linear, staggered),
                              ("softmax", softmax, staggered),
                              ("T0W0R1", read_selective, staggered),
                              ("T1W1R1", full, staggered),
                              ("small_inner", narrow, staggered)):
        output_tensor = model(torch.from_numpy(data["tokens"])).float()
        loss = output_tensor.square().mean()
        loss.backward()
        finite[name] = bool(torch.isfinite(output_tensor).all()
                            and torch.isfinite(loss))
    report = {
        "status": "PASS",
        "staggered_write_is_previous_action": bool(np.array_equal(
            written_arm, staggered["actions"][:, :-1])),
        "oracle_is_finite": bool(np.isfinite(oracle).all()),
        "model_forward_backward_is_finite": finite,
        "transformer_arms_share_initial_state": bool(
            all(torch.equal(value, softmax.state_dict()[name])
                for name, value in linear.state_dict().items())),
        "mamba_arms_share_initial_state": bool(
            all(torch.equal(a, b) for a, b in
                zip(read_selective.state_dict().values(), full.state_dict().values()))),
    }
    if not (all(value for key, value in report.items() if key != "status")
            and all(finite.values())):
        report["status"] = "FAIL"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("list", help="show the grid size or one indexed cell")
    show.add_argument("--study", choices=STUDIES)
    show.add_argument("--index", type=int)

    run = sub.add_parser("run", help="train one candidate (a shared-parent group for RoPE heatmaps)")
    run.add_argument("--study", choices=STUDIES, required=True)
    run.add_argument("--index", type=int, required=True)
    run.add_argument(
        "--out", type=pathlib.Path, default=REPO / "outputs" / "content_routing"
    )
    run.add_argument("--device", default="auto")

    aggregate = sub.add_parser("summarize", help="reduce complete results to plot_data.json")
    aggregate.add_argument(
        "--results", type=pathlib.Path,
        default=REPO / "outputs" / "content_routing",
    )
    aggregate.add_argument(
        "--out", type=pathlib.Path,
        default=REPO / "outputs" / "content_routing" / "plot_data.json",
    )

    check = sub.add_parser("smoke", help="run a small CPU check of every model path")
    check.add_argument(
        "--out", type=pathlib.Path,
        default=REPO / "outputs" / "content_routing" / "smoke.json",
    )

    args = parser.parse_args()
    if args.command == "list":
        cfg = load_config()
        if args.study is None:
            print(json.dumps({
                name: len(experiment_grid(name, cfg)) for name in STUDIES
            }, indent=2))
        else:
            cells = experiment_grid(args.study, cfg)
            if args.index is None:
                print(json.dumps({"study": args.study, "cells": len(cells)}, indent=2))
            elif 0 <= args.index < len(cells):
                print(json.dumps(cells[args.index], indent=2))
            else:
                raise SystemExit(f"index must be in 0..{len(cells) - 1}")
    elif args.command == "run":
        run_one(args)
    elif args.command == "summarize":
        summarize(args.results, args.out)
    else:
        smoke(args.out)


if __name__ == "__main__":
    main()
