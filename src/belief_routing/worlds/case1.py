"""Gaussian Case-1 world used for stationary belief-maintenance experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Case1Batch:
    tokens: torch.Tensor
    targets: torch.Tensor
    bayes: torch.Tensor | None
    regressors: torch.Tensor
    observations: torch.Tensor


class Case1World:
    """Sample ``z_t = (x_{t+1}, y_t, x_t)`` from the paper's Case 1."""

    def __init__(
        self,
        sigma_x: torch.Tensor,
        sigma_theta: torch.Tensor,
        noise_variance: float,
    ) -> None:
        if sigma_x.ndim != 2 or sigma_x.shape[0] != sigma_x.shape[1]:
            raise ValueError("sigma_x must be a square matrix")
        if sigma_theta.shape != sigma_x.shape:
            raise ValueError("sigma_theta must have the same shape as sigma_x")
        if noise_variance <= 0:
            raise ValueError("noise_variance must be positive")
        torch.linalg.cholesky(sigma_x)
        torch.linalg.cholesky(sigma_theta)
        self.sigma_x = sigma_x
        self.sigma_theta = sigma_theta
        self.noise_variance = noise_variance
        self.dimension = sigma_x.shape[0]
        self.input_dim = 2 * self.dimension + 1

    def sample(
        self,
        batch_size: int,
        horizon: int,
        *,
        generator: torch.Generator | None = None,
        with_bayes: bool = False,
    ) -> Case1Batch:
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
        observations = torch.einsum("btp,bp->bt", regressors, theta) + noise
        tokens = torch.cat(
            [
                regressors[:, 1:],
                observations[:, :-1, None],
                regressors[:, :-1],
            ],
            dim=-1,
        )
        bayes = self._bayes_predictions(regressors, observations) if with_bayes else None
        return Case1Batch(
            tokens=tokens,
            targets=observations[:, 1:],
            bayes=bayes,
            regressors=regressors,
            observations=observations,
        )

    @torch.no_grad()
    def _bayes_predictions(
        self, regressors: torch.Tensor, observations: torch.Tensor
    ) -> torch.Tensor:
        x = regressors[:, :-1]
        y = observations[:, :-1]
        precision = torch.linalg.inv(self.sigma_theta)[None, None]
        precision = precision + (
            x[..., :, None] * x[..., None, :] / self.noise_variance
        ).cumsum(dim=1)
        natural = (x * y[..., None] / self.noise_variance).cumsum(dim=1)
        posterior_mean = torch.linalg.solve(
            precision, natural[..., None]
        ).squeeze(-1)
        return (regressors[:, 1:] * posterior_mean).sum(dim=-1)


def cumulative_regret(prediction: torch.Tensor, bayes: torch.Tensor) -> torch.Tensor:
    """Low-variance empirical excess squared loss, averaged over episodes."""
    if prediction.shape != bayes.shape:
        raise ValueError("prediction and bayes must have matching shapes")
    return (prediction - bayes).square().sum(dim=1).mean()
