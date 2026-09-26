"""Gaussian Case-2a world with deterministic positional response routing."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .case1 import Case1Batch, Case1World


@dataclass(frozen=True)
class Case2aBatch(Case1Batch):
    """A routed batch; ``matched_target_mask`` indexes its T prediction rows."""

    matched_target_mask: torch.Tensor


class Case2aWorld(Case1World):
    """Sample ``z_t = (x_{t+1}, y_t, x_t)`` with ``y_s = x_{s-K}^T theta + eps_s``.

    Responses ``y_1, ..., y_K`` are zero. As in Case 1, ``horizon=T``
    means T tokens, predicting ``y_2, ..., y_{T+1}``, with T+1 regressors
    and observations for evaluating predictions. The model's tokens never include
    an extra routed source field.

    For K <= T, target ``y_{K+1}`` (row K-1) is matched but has zero Bayes
    mean because no response has arrived yet. The following T-K prediction
    rows, at times ``t=K+n`` for ``n=1, ..., T-K``, use n matched responses
    and query ``x_{n+1}``. Earlier unmatched targets also have zero mean.
    """

    def __init__(
        self,
        sigma_x: torch.Tensor,
        sigma_theta: torch.Tensor,
        noise_variance: float,
        route_lag: int,
    ) -> None:
        if isinstance(route_lag, bool) or not isinstance(route_lag, int) or route_lag < 1:
            raise ValueError("route_lag must be a positive integer")
        super().__init__(sigma_x, sigma_theta, noise_variance)
        self.route_lag = route_lag

    def sample(
        self,
        batch_size: int,
        horizon: int,
        *,
        generator: torch.Generator | None = None,
        with_bayes: bool = False,
    ) -> Case2aBatch:
        if batch_size < 1 or horizon < 1:
            raise ValueError("batch_size and horizon must be positive")
        device, dtype = self.sigma_x.device, self.sigma_x.dtype
        regressors = torch.randn(
            batch_size,
            horizon + 1,
            self.dimension,
            device=device,
            dtype=dtype,
            generator=generator,
        ) @ torch.linalg.cholesky(self.sigma_x).T
        theta = torch.randn(
            batch_size,
            self.dimension,
            device=device,
            dtype=dtype,
            generator=generator,
        ) @ torch.linalg.cholesky(self.sigma_theta).T
        noise = torch.randn(
            batch_size,
            horizon + 1,
            device=device,
            dtype=dtype,
            generator=generator,
        ) * self.noise_variance**0.5
        observations = noise.new_zeros(batch_size, horizon + 1)
        matched_count = max(horizon + 1 - self.route_lag, 0)
        if matched_count:
            observations[:, self.route_lag:] = torch.einsum(
                "btp,bp->bt", regressors[:, :matched_count], theta
            ) + noise[:, self.route_lag:]
        tokens = torch.cat(
            [regressors[:, 1:], observations[:, :-1, None], regressors[:, :-1]],
            dim=-1,
        )
        bayes = self._bayes_predictions(regressors, observations) if with_bayes else None
        # Row t-1 predicts y_(t+1), which is matched exactly when t >= K.
        matched_target_mask = torch.arange(1, horizon + 1, device=device) >= self.route_lag
        return Case2aBatch(
            tokens=tokens,
            targets=observations[:, 1:],
            bayes=bayes,
            regressors=regressors,
            observations=observations,
            matched_target_mask=matched_target_mask,
        )

    @torch.no_grad()
    def _bayes_predictions(
        self, regressors: torch.Tensor, observations: torch.Tensor
    ) -> torch.Tensor:
        """Online posterior means using only responses already in the tokens."""
        horizon = observations.shape[1] - 1
        prediction = observations.new_zeros(observations.shape[0], horizon)
        arrived_count = horizon - self.route_lag
        if arrived_count <= 0:
            return prediction

        # At t=K+n, pair x_1..x_n with y_(K+1)..y_(K+n), then query x_(n+1).
        x = regressors[:, :arrived_count]
        y = observations[:, self.route_lag:horizon]
        precision = torch.linalg.inv(self.sigma_theta)[None, None]
        precision = precision + (
            x[..., :, None] * x[..., None, :] / self.noise_variance
        ).cumsum(dim=1)
        natural = (x * y[..., None] / self.noise_variance).cumsum(dim=1)
        posterior_mean = torch.linalg.solve(precision, natural[..., None]).squeeze(-1)
        prediction[:, self.route_lag:] = (
            regressors[:, 1:arrived_count + 1] * posterior_mean
        ).sum(dim=-1)
        return prediction
