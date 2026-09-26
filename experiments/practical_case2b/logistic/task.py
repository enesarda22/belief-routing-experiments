"""Contextual logistic rewards with content-addressed delays.

The arm/key/reward token channels (45 at R=32) form the staggered interface. Two
channels append the current context and the preceding-step context. In
particular, neither the arriving reward's source arm nor its source context is
revealed in the input. Source pairing is training-only alignment supervision;
there is no source-arm classification loss and no teacher at inference.

Generation never computes an oracle. The numerical Bayes filter uses only the
observed action/context/key history and rewards that have arrived, not beta or
redundant source metadata. Its per-arm one-dimensional posteriors are integrated
in float64 using Gauss--Legendre quadrature and log-space normalization.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np




_CODEBOOKS = {}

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


def base_spans(r_arms: int, r_key: int, cfg: dict) -> dict[str, tuple[int, int] | int]:
    dk = int(cfg["task"]["key_dimensions"][str(r_key)])
    i, spans = 0, {}
    for name, width in (("q_arm", r_arms), ("q_key", dk), ("sign", 1),
                        ("mask", 1), ("w_arm", r_arms), ("w_key", dk),
                        ("w_valid", 1)):
        spans[name] = (i, i + width)
        i += width
    spans["total"] = i
    return spans

def task_config(cfg: dict) -> dict:
    values = cfg["task"]
    variance = float(values["prior_variance"])
    lower, upper = (float(values[k]) for k in
                    ("context_magnitude_min", "context_magnitude_max"))
    if not math.isfinite(variance) or variance <= 0:
        raise ValueError("prior_variance must be positive and finite")
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
        raise ValueError("context magnitudes must satisfy 0 < min <= max < infinity")
    return values


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -np.asarray(x, dtype=np.float64)))


def staggered_spans(r_arms: int, r_key: int, cfg: dict) -> dict:
    spans = dict(base_spans(r_arms, r_key, cfg))
    width = spans["total"]
    spans["q_context"] = (width, width + 1)
    spans["w_context"] = (width + 1, width + 2)
    spans["total"] = width + 2
    return spans


def make_tokens(actions: np.ndarray, keys: np.ndarray, contexts: np.ndarray,
                rewards: np.ndarray, r_arms: int, r_key: int, cfg: dict) -> np.ndarray:
    """Observable-only construction, independent of latent/source metadata."""
    n, length = actions.shape
    if any(value.shape != actions.shape for value in (keys, contexts, rewards)):
        raise ValueError("actions, keys, contexts and rewards must share B x T shape")
    spans = staggered_spans(r_arms, r_key, cfg)
    rho = previous_occurrence(keys, r_key)
    arrived = rho >= 0
    source_y = np.take_along_axis(rewards, np.maximum(rho, 0), axis=1)
    rows, steps = np.arange(n)[:, None], np.arange(length)[None, :]
    tokens = np.zeros((n, length, spans["total"]), dtype=np.float32)
    tokens[rows, steps, spans["q_arm"][0] + actions] = 1.0
    tokens[:, :, slice(*spans["q_key"])] = codebook(r_key, cfg)[keys]
    tokens[:, :, spans["sign"][0]] = np.where(arrived, 2 * source_y - 1, 0.0)
    tokens[:, :, spans["mask"][0]] = arrived
    tokens[:, :, spans["q_context"][0]] = contexts
    tokens[rows, steps[:, 1:], spans["w_arm"][0] + actions[:, :-1]] = 1.0
    tokens[:, 1:, slice(*spans["w_key"])] = codebook(r_key, cfg)[keys[:, :-1]]
    tokens[:, 1:, spans["w_valid"][0]] = 1.0
    tokens[:, 1:, spans["w_context"][0]] = contexts[:, :-1]
    return tokens


def generate_staggered(n: int, seed: int, r_arms: int, r_key: int,
                       length: int, cfg: dict) -> dict:
    """Generate realized labels without computing an oracle or exposing beta."""
    if min(n, r_arms, r_key, length) < 1:
        raise ValueError("episode, arm, key and length counts must be positive")
    config = task_config(cfg)
    rng = np.random.default_rng(seed)
    beta = rng.normal(0.0, math.sqrt(config["prior_variance"]), (n, r_arms))
    actions = rng.integers(0, r_arms, size=(n, length))
    keys = cyclic_keys(rng, n, r_key, length)
    signs = 2 * rng.integers(0, 2, size=(n, length)) - 1
    magnitudes = rng.uniform(config["context_magnitude_min"],
                             config["context_magnitude_max"], (n, length))
    contexts = signs * magnitudes
    means = sigmoid(np.take_along_axis(beta, actions, axis=1) * contexts)
    rewards = (rng.random((n, length)) < means).astype(np.float64)
    rho = previous_occurrence(keys, r_key)
    arrived = rho >= 0
    source = np.maximum(rho, 0)
    # Metadata only. Unavailable arrivals are masked/zeroed rather than fake data.
    source_arm = np.where(arrived, np.take_along_axis(actions, source, axis=1), 0)
    source_y = np.where(arrived, np.take_along_axis(rewards, source, axis=1), 0.0)
    source_context = np.where(arrived, np.take_along_axis(contexts, source, axis=1), 0.0)
    tokens = make_tokens(actions, keys, contexts, rewards, r_arms, r_key, cfg)
    return {"beta": beta, "actions": actions, "keys": keys, "context": contexts,
            "rho": rho, "y": rewards, "arrived": arrived, "src_arm": source_arm,
            "src_y": source_y, "src_context": source_context, "R_arms": r_arms,
            "R_key": r_key, "T": length, "tokens": tokens,
            "targets": rewards.astype(np.float32)}


@lru_cache(maxsize=16)
def quadrature_rule(order: int, bound: float, variance: float) -> tuple[np.ndarray, np.ndarray]:
    if int(order) != order or order < 8 or not math.isfinite(bound) or bound <= 0:
        raise ValueError("quadrature requires integer order >= 8 and finite positive bound")
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    nodes = np.asarray(nodes * bound, dtype=np.float64)
    log_weights = np.log(weights * bound) - nodes ** 2 / (2.0 * variance)
    log_weights -= np.max(log_weights)
    log_weights -= np.log(np.sum(np.exp(log_weights)))
    nodes.setflags(write=False)
    log_weights.setflags(write=False)
    return nodes, log_weights


def logistic_oracle(data: dict, cfg: dict, quadrature_order: int | None = None,
                    bound: float | None = None) -> np.ndarray:
    """Update the key-matched source posterior, then predict the current query.

    Recompute route and feedback from history: beta, source metadata, targets and
    tokens are never read. At step t, the only reward consulted is y[rho(t)] with
    rho(t) < t. Rows are processed in blocks of at most 256 episodes, bounding
    workspace memory for evaluation banks without changing arithmetic.
    """
    config = task_config(cfg)
    numerical = cfg["oracle"]
    order = int(numerical["quadrature_order"] if quadrature_order is None else quadrature_order)
    limit = float(numerical["quadrature_bound"] if bound is None else bound)
    nodes, prior_log_weights = quadrature_rule(order, limit, float(config["prior_variance"]))
    actions, contexts, rewards, keys = (np.asarray(data[k]) for k in
                                        ("actions", "context", "y", "keys"))
    n, length = actions.shape
    if any(value.shape != actions.shape for value in (contexts, rewards, keys)):
        raise ValueError("actions, context, y and keys must share B x T shape")
    rho = previous_occurrence(keys, int(data["R_key"]))
    predictions = np.empty((n, length), dtype=np.float64)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        a, c, y, route = (array[start:stop] for array in (actions, contexts, rewards, rho))
        rows = np.arange(stop - start)
        log_weights = np.broadcast_to(prior_log_weights,
                                      (stop - start, int(data["R_arms"]), order)).copy()
        for t in range(length):
            arrived_rows = rows[route[:, t] >= 0]
            if arrived_rows.size:
                source = route[arrived_rows, t]
                source_arm = a[arrived_rows, source]
                signed_context = (2 * y[arrived_rows, source] - 1) * c[arrived_rows, source]
                likelihood = -np.logaddexp(0.0, -signed_context[:, None] * nodes[None, :])
                updated = log_weights[arrived_rows, source_arm] + likelihood
                updated -= np.max(updated, axis=1, keepdims=True)
                updated -= np.log(np.sum(np.exp(updated), axis=1, keepdims=True))
                log_weights[arrived_rows, source_arm] = updated
            selected = log_weights[rows, a[:, t]]
            probabilities = sigmoid(c[:, t, None] * nodes[None, :])
            predictions[start:stop, t] = np.sum(np.exp(selected) * probabilities, axis=1)
    return predictions
