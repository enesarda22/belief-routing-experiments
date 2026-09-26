"""Delayed contextual logistic bandit and its one-dimensional Bayes filter."""

from functools import lru_cache
import math

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -x))


def bernoulli_kl(p, q):
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(p == 0, 0.0, p * (np.log(p) - np.log(q)))
        second = np.where(p == 1, 0.0, (1 - p) * (np.log1p(-p) - np.log1p(-q)))
    return first + second


def bayes_normalized_score(oracle, predictions, scored_mask):
    baseline = float(bernoulli_kl(oracle, 0.5)[scored_mask].sum())
    if baseline <= 1e-12:
        raise ValueError("The score is undefined without prior-to-Bayes gain")
    return 1.0 - float(bernoulli_kl(oracle, predictions)[scored_mask].sum()) / baseline


@lru_cache(maxsize=16)
def quadrature_rule(order, bound, prior_variance):
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    nodes = np.asarray(nodes * bound, dtype=np.float64)
    log_weights = np.log(weights * bound) - nodes**2 / (2.0 * prior_variance)
    log_weights -= np.max(log_weights)
    log_weights -= np.log(np.sum(np.exp(log_weights)))
    nodes.setflags(write=False)
    log_weights.setflags(write=False)
    return nodes, log_weights


def logistic_oracle(actions, contexts, rewards, cfg):
    """Update the source arm at t-delay, then predict the current arm at t."""
    task, numerical = cfg["task"], cfg["oracle"]
    nodes, prior = quadrature_rule(numerical["quadrature_order"],
                                   numerical["quadrature_bound"], task["prior_variance"])
    episodes, length = actions.shape
    log_weights = np.broadcast_to(prior, (episodes, task["arms"], len(nodes))).copy()
    predictions = np.empty((episodes, length), dtype=np.float64)
    rows = np.arange(episodes)
    for t in range(length):
        if t >= task["delay"]:
            source = t - task["delay"]
            arms = actions[:, source]
            signed_context = (2 * rewards[:, source] - 1) * contexts[:, source]
            likelihood = -np.logaddexp(0.0, -signed_context[:, None] * nodes[None, :])
            updated = log_weights[rows, arms] + likelihood
            updated -= np.max(updated, axis=1, keepdims=True)
            updated -= np.log(np.sum(np.exp(updated), axis=1, keepdims=True))
            log_weights[rows, arms] = updated
        selected = log_weights[rows, actions[:, t]]
        predictions[:, t] = np.sum(
            np.exp(selected) * sigmoid(contexts[:, t, None] * nodes[None, :]), axis=1)
    return predictions


def generate(episodes, seed, cfg, length=None, with_oracle=True):
    """Generate observable tokens and delayed-feedback targets."""
    task = cfg["task"]
    arms, delay = task["arms"], task["delay"]
    length = task["sequence_length"] if length is None else length
    rng = np.random.default_rng(seed)
    beta = rng.normal(0.0, math.sqrt(task["prior_variance"]), (episodes, arms))
    actions = rng.integers(0, arms, size=(episodes, length), dtype=np.int64)
    signs = 2 * rng.integers(0, 2, size=(episodes, length)) - 1
    magnitudes = rng.uniform(task["context_magnitude_min"], task["context_magnitude_max"],
                             (episodes, length))
    contexts = signs * magnitudes
    probabilities = sigmoid(beta[np.arange(episodes)[:, None], actions] * contexts)
    rewards = (rng.random((episodes, length)) < probabilities).astype(np.float64)
    tokens = np.zeros((episodes, length, 2 * arms + 3), dtype=np.float32)
    b, t = np.indices(actions.shape)
    tokens[b, t, actions] = 1.0
    if length > delay:
        tokens[:, delay:, 2 * arms] = 2 * rewards[:, :-delay] - 1
        tokens[:, delay:, 2 * arms + 1] = 1.0
    tokens[:, :, 2 * arms + 2] = contexts
    mask = np.broadcast_to(np.arange(length)[None, :] >= delay, (episodes, length)).copy()
    return {"tokens": tokens, "targets": rewards.astype(np.float32),
            "actions": actions, "contexts": contexts, "rewards": rewards,
            "oracle": logistic_oracle(actions, contexts, rewards, cfg) if with_oracle else None,
            "scored_mask": mask}
