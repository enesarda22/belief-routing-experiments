"""Gaussian Case-2b world with previous-key-occurrence response routing."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .case1 import Case1Batch, Case1World


@dataclass(frozen=True)
class Case2bBatch(Case1Batch):
    """Keys and routes use zero-based indices; unmatched routes equal -1."""

    matched_target_mask: torch.Tensor
    key_indices: torch.Tensor
    route_indices: torch.Tensor


class Case2bWorld(Case1World):
    """Sample ``z_t=(psi_(t+1), x_(t+1), y_t, psi_t, x_t)``.

    Each cycle independently permutes the fixed codebook. A response uses
    the regressor at its key's previous occurrence; the first cycle has
    zero responses. As in Case 1, T tokens predict ``y_2, ..., y_(T+1)``.
    The T+1 regressors, observations, keys, and routes are kept for auditing.
    """

    def __init__(
        self,
        sigma_x: torch.Tensor,
        sigma_theta: torch.Tensor,
        noise_variance: float,
        codebook: torch.Tensor,
    ) -> None:
        super().__init__(sigma_x, sigma_theta, noise_variance)
        if codebook.ndim != 2 or min(codebook.shape) < 1:
            raise ValueError("codebook must be a nonempty matrix of key vectors")
        codebook = codebook.to(device=sigma_x.device, dtype=sigma_x.dtype)
        if not torch.isfinite(codebook).all() or not torch.allclose(
            codebook.square().sum(dim=-1), codebook.new_ones(codebook.shape[0])
        ):
            raise ValueError("codebook rows must be finite unit vectors")
        if torch.unique(codebook, dim=0).shape[0] != codebook.shape[0]:
            raise ValueError("codebook rows must be distinct")
        self.codebook = codebook.clone()
        self.num_keys, self.key_dimension = codebook.shape
        self.input_dim = 2 * self.key_dimension + 2 * self.dimension + 1

    def sample(
        self,
        batch_size: int,
        horizon: int,
        *,
        generator: torch.Generator | None = None,
        with_bayes: bool = False,
    ) -> Case2bBatch:
        if batch_size < 1 or horizon < 1:
            raise ValueError("batch_size and horizon must be positive")
        device, dtype = self.sigma_x.device, self.sigma_x.dtype
        regressors = torch.randn(
            batch_size, horizon + 1, self.dimension,
            device=device, dtype=dtype, generator=generator,
        ) @ torch.linalg.cholesky(self.sigma_x).T
        theta = torch.randn(
            batch_size, self.dimension,
            device=device, dtype=dtype, generator=generator,
        ) @ torch.linalg.cholesky(self.sigma_theta).T
        noise = torch.randn(
            batch_size, horizon + 1,
            device=device, dtype=dtype, generator=generator,
        ) * self.noise_variance**0.5

        # Sorting independent random priorities generates all cycle permutations
        # together. Inverse permutations locate each key in the preceding cycle.
        cycles = (horizon + self.num_keys) // self.num_keys
        permutations = torch.rand(
            batch_size, cycles, self.num_keys,
            device=device, dtype=torch.float64, generator=generator,
        ).argsort(dim=-1)
        routes = torch.full_like(permutations, -1)
        offsets = torch.arange(cycles - 1, device=device) * self.num_keys
        routes[:, 1:] = permutations[:, :-1].argsort(dim=-1).gather(
            -1, permutations[:, 1:]
        ) + offsets[None, :, None]
        key_indices = permutations.flatten(1)[:, :horizon + 1]
        route_indices = routes.flatten(1)[:, :horizon + 1]
        routed_x = self._routed_regressors(regressors, route_indices)
        observations = torch.einsum("btp,bp->bt", routed_x, theta) + noise
        observations = observations.masked_fill(route_indices < 0, 0)
        keys = self.codebook[key_indices]
        tokens = torch.cat(
            [keys[:, 1:], regressors[:, 1:], observations[:, :-1, None],
             keys[:, :-1], regressors[:, :-1]],
            dim=-1,
        )
        bayes = self._bayes_predictions(
            regressors, observations, route_indices
        ) if with_bayes else None
        return Case2bBatch(
            tokens=tokens,
            targets=observations[:, 1:],
            bayes=bayes,
            regressors=regressors,
            observations=observations,
            matched_target_mask=torch.arange(1, horizon + 1, device=device) >= self.num_keys,
            key_indices=key_indices,
            route_indices=route_indices,
        )

    @staticmethod
    def _routed_regressors(
        regressors: torch.Tensor, route_indices: torch.Tensor
    ) -> torch.Tensor:
        routed = regressors.gather(
            1, route_indices.clamp_min(0)[..., None].expand(-1, -1, regressors.shape[-1])
        )
        return routed.masked_fill(route_indices[..., None] < 0, 0)

    @torch.no_grad()
    def _bayes_predictions(
        self,
        regressors: torch.Tensor,
        observations: torch.Tensor,
        route_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Pair arrived responses with routed regressors before querying the posterior."""
        routed_x = self._routed_regressors(regressors, route_indices)
        x, y = routed_x[:, :-1], observations[:, :-1]
        precision = torch.linalg.inv(self.sigma_theta)[None, None] + (
            x[..., :, None] * x[..., None, :] / self.noise_variance
        ).cumsum(dim=1)
        natural = (x * y[..., None] / self.noise_variance).cumsum(dim=1)
        posterior = torch.linalg.solve(precision, natural[..., None]).squeeze(-1)
        return (routed_x[:, 1:] * posterior).sum(dim=-1)
