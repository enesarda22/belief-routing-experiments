"""Closed-form stationary-kernel predictions used by the experiments."""

from __future__ import annotations

import math

import torch


def symmetric_square_root(matrix: torch.Tensor) -> torch.Tensor:
    """Return the symmetric square root of a positive-definite matrix."""
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    if torch.any(eigenvalues <= 0):
        raise ValueError("matrix must be positive definite")
    return (eigenvectors * eigenvalues.sqrt()) @ eigenvectors.T


def belief_spectrum(
    sigma_x: torch.Tensor,
    sigma_theta: torch.Tensor,
    noise_variance: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sqrt_sigma_x, U, lambda, v)`` from Proposition 1."""
    if noise_variance <= 0:
        raise ValueError("noise_variance must be positive")
    sqrt_sigma_x = symmetric_square_root(sigma_x)
    q = sqrt_sigma_x @ sigma_theta @ sqrt_sigma_x
    belief_variance, directions = torch.linalg.eigh(q)
    innovation_variance = belief_variance + belief_variance.sum() + noise_variance
    return sqrt_sigma_x, directions, belief_variance, innovation_variance


def optimal_attention_window(
    horizon: int,
    sigma_x: torch.Tensor,
    sigma_theta: torch.Tensor,
    noise_variance: float,
) -> float:
    """The real-valued leading-order optimum ``L^star(T)`` from Proposition 1."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    _, _, belief_variance, innovation_variance = belief_spectrum(
        sigma_x, sigma_theta, noise_variance
    )
    return math.sqrt(
        3.0
        * horizon
        * float(innovation_variance.sum())
        / float(belief_variance.sum())
    )


def optimal_ssm_decays(
    horizon: int,
    sigma_x: torch.Tensor,
    sigma_theta: torch.Tensor,
    noise_variance: float,
) -> torch.Tensor:
    """Return the modewise leading-order SSM decays ``alpha_i^star(T)``."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    _, _, belief_variance, innovation_variance = belief_spectrum(
        sigma_x, sigma_theta, noise_variance
    )
    width = 2.0 * torch.sqrt(innovation_variance * horizon / belief_variance)
    return (width - 1.0) / (width + 1.0)


def uniform_kernel(
    lags: torch.Tensor,
    context_length: int,
    dimension: int,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Uniform attention kernel in the theorem's whitened eigenbasis."""
    if context_length < 1 or dimension < 1:
        raise ValueError("context_length and dimension must be positive")
    if dtype is None:
        dtype = lags.dtype if lags.is_floating_point() else torch.get_default_dtype()
    mass = (lags < context_length).to(dtype=dtype)
    identity = torch.eye(dimension, dtype=mass.dtype, device=lags.device)
    return mass[:, None, None] * identity / context_length


def exponential_kernel(lags: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """Modewise exponential SSM kernel in the whitened eigenbasis."""
    values = (1.0 - decay)[None, :] * decay[None, :] ** lags[:, None]
    return torch.diag_embed(values)
