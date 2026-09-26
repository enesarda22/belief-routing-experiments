"""Case 2.a Beta–Bernoulli bandits: train, select, test, and summarize."""

from pathlib import Path

import numpy as np

from belief_routing.positional import PositionalExperiment
from lag_initialization import initialize_lag_head

HERE = Path(__file__).resolve().parent


def exact_beta_filter(actions: np.ndarray, rewards: np.ndarray,
                      delay: int, arms: int | None = None) -> np.ndarray:
    """Beta(1,1) posterior predictive after each delayed arrival."""
    episodes, length = actions.shape
    arms = int(arms or (actions.max() + 1))
    alpha = np.ones((episodes, arms), dtype=np.float64)
    beta = np.ones((episodes, arms), dtype=np.float64)
    prediction = np.full((episodes, length), 0.5, dtype=np.float64)
    rows = np.arange(episodes)
    for step in range(length):
        if step >= delay:
            source = step - delay
            arm = actions[:, source]
            outcome = rewards[:, source]
            alpha[rows, arm] += outcome
            beta[rows, arm] += 1.0 - outcome
        arm = actions[:, step]
        prediction[:, step] = alpha[rows, arm] / (alpha[rows, arm] + beta[rows, arm])
    return prediction


def generate(episodes: int, seed: int, cfg: dict, *, length: int | None = None,
             with_oracle: bool = True) -> dict:
    task = cfg["task"]
    arms, delay = int(task["arms"]), int(task["delay"])
    length = int(length or task["sequence_length"])
    rng = np.random.default_rng(seed)
    means = rng.random((episodes, arms))
    actions = rng.integers(0, arms, size=(episodes, length))
    rewards = (rng.random((episodes, length))
               < np.take_along_axis(means, actions, axis=1)).astype(np.float64)

    tokens = np.zeros((episodes, length, 2 * arms + 2), dtype=np.float32)
    rows, steps = np.arange(episodes)[:, None], np.arange(length)[None, :]
    tokens[rows, steps, actions] = 1.0
    arrived = steps >= delay
    source_steps = np.where(arrived, steps - delay, 0)
    source_rewards = np.take_along_axis(rewards, source_steps, axis=1)
    tokens[:, :, 2 * arms] = np.where(
        arrived, 2.0 * source_rewards - 1.0, 0.0).astype(np.float32)
    tokens[:, :, 2 * arms + 1] = arrived.astype(np.float32)
    return {
        "tokens": tokens,
        "targets": rewards.astype(np.float32),
        "actions": actions,
        "rewards": rewards,
        "oracle": exact_beta_filter(actions, rewards, delay, arms) if with_oracle else None,
        "scored_mask": np.arange(length) >= delay,
    }


def bernoulli_kl(p: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12)
    q = np.clip(np.asarray(q, np.float64), 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def capability_score(bank: dict, logits: np.ndarray) -> float:
    with np.errstate(over="ignore"):
        probabilities = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    mask = bank["scored_mask"]
    oracle = bank["oracle"][:, mask]
    excess = bernoulli_kl(oracle, probabilities[:, mask]).sum()
    baseline = bernoulli_kl(oracle, 0.5).sum()
    return float(1.0 - excess / baseline)


experiment = PositionalExperiment(HERE, generate, capability_score, initialize_lag_head)


if __name__ == "__main__":
    experiment.main()
