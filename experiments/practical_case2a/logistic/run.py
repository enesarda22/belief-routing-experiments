"""Case 2.a logistic bandits: train, select, test, and summarize."""

from pathlib import Path

import numpy as np

from belief_routing.positional import PositionalExperiment
from initialization import initialize_lag_head, initialize_mamba_lag
from task import bayes_normalized_score, generate, sigmoid

HERE = Path(__file__).resolve().parent


def score(bank, logits):
    predictions = np.clip(sigmoid(logits), 1e-12, 1 - 1e-12)
    return bayes_normalized_score(bank["oracle"], predictions, bank["scored_mask"])


experiment = PositionalExperiment(HERE, generate, score, initialize_lag_head, initialize_mamba_lag)


if __name__ == "__main__":
    experiment.main()
