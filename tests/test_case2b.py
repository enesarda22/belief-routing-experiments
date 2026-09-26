"""Equation, permutation, and online-causality checks for content routing."""

import unittest

import torch

from belief_routing.worlds import Case2bWorld


class Case2bTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sigma_x = torch.tensor([[1.5, 0.3], [0.3, 0.8]], dtype=torch.float64)
        self.sigma_theta = torch.tensor([[0.9, -0.2], [-0.2, 1.2]], dtype=torch.float64)
        self.codebook = torch.eye(3, dtype=torch.float64)
        self.variance = 0.4
        self.world = Case2bWorld(
            self.sigma_x, self.sigma_theta, self.variance, self.codebook
        )

    def test_previous_occurrences_equations_tokens_and_masks(self) -> None:
        batch_size = 3
        for horizon in (1, 2, 3, 4, 8, 12):
            with self.subTest(horizon=horizon):
                batch = self.world.sample(
                    batch_size, horizon, generator=torch.Generator().manual_seed(11)
                )
                # Compute routes independently by explicitly tracking past keys.
                routes = torch.full_like(batch.key_indices, -1)
                for b in range(batch_size):
                    previous = {}
                    for s, key in enumerate(batch.key_indices[b].tolist()):
                        routes[b, s] = previous.get(key, -1)
                        previous[key] = s
                    for start in range(0, horizon - 1, 3):
                        torch.testing.assert_close(
                            batch.key_indices[b, start:start + 3].sort().values,
                            torch.arange(3),
                        )
                torch.testing.assert_close(batch.route_indices, routes)

                # Replay only Gaussian draws; routing itself is checked above.
                generator = torch.Generator().manual_seed(11)
                x = torch.randn(
                    batch_size, horizon + 1, 2, dtype=torch.float64, generator=generator
                ) @ torch.linalg.cholesky(self.sigma_x).T
                theta = torch.randn(
                    batch_size, 2, dtype=torch.float64, generator=generator
                ) @ torch.linalg.cholesky(self.sigma_theta).T
                noise = torch.randn(
                    batch_size, horizon + 1, dtype=torch.float64, generator=generator
                ) * self.variance**0.5
                expected_y = torch.zeros_like(noise)
                for b in range(batch_size):
                    for s in range(horizon + 1):
                        if routes[b, s] >= 0:
                            expected_y[b, s] = x[b, routes[b, s]] @ theta[b] + noise[b, s]
                torch.testing.assert_close(batch.regressors, x)
                torch.testing.assert_close(batch.observations, expected_y)
                self.assertEqual(batch.tokens.shape, (batch_size, horizon, 11))
                self.assertIsNone(batch.bayes)
                keys = self.codebook[batch.key_indices]
                expected_tokens = torch.cat(
                    [keys[:, 1:], x[:, 1:], expected_y[:, :-1, None],
                     keys[:, :-1], x[:, :-1]], dim=-1,
                )
                torch.testing.assert_close(batch.tokens, expected_tokens)
                torch.testing.assert_close(batch.targets, expected_y[:, 1:])
                torch.testing.assert_close(
                    batch.matched_target_mask, torch.arange(1, horizon + 1) >= 3
                )
                torch.testing.assert_close(
                    batch.route_indices[:, 1:] >= 0,
                    batch.matched_target_mask.expand(batch_size, -1),
                )

    def test_online_bayes_and_no_future_response_leak(self) -> None:
        batch_size, horizon = 2, 10
        batch = self.world.sample(
            batch_size, horizon, generator=torch.Generator().manual_seed(29),
            with_bayes=True,
        )
        expected = torch.zeros_like(batch.targets)
        for b in range(batch_size):
            precision = torch.linalg.inv(self.sigma_theta)
            natural = torch.zeros(2, dtype=torch.float64)
            for t in range(horizon):
                route = batch.route_indices[b, t]
                if route >= 0:
                    x = batch.regressors[b, route]
                    precision = precision + torch.outer(x, x) / self.variance
                    natural = natural + x * batch.observations[b, t] / self.variance
                target_route = batch.route_indices[b, t + 1]
                if target_route >= 0:
                    expected[b, t] = batch.regressors[b, target_route] @ torch.linalg.solve(
                        precision, natural
                    )
        torch.testing.assert_close(batch.bayes, expected)
        self.assertEqual(int(torch.count_nonzero(batch.bayes[:, :3])), 0)
        for t in range(1, horizon + 1):
            changed = batch.observations.clone()
            changed[:, t:] += 100.0
            changed_bayes = self.world._bayes_predictions(
                batch.regressors, changed, batch.route_indices
            )
            torch.testing.assert_close(changed_bayes[:, :t], batch.bayes[:, :t])

        # First-cycle placeholders never contribute posterior precision or evidence.
        changed = batch.observations.clone()
        changed[:, :3] = 100.0
        torch.testing.assert_close(
            self.world._bayes_predictions(batch.regressors, changed, batch.route_indices),
            batch.bayes,
        )

    def test_determinism_scalar_world_and_invalid_codebooks(self) -> None:
        scalar = torch.eye(1, dtype=torch.float64)
        world = Case2bWorld(scalar, scalar, 1.0, self.codebook)
        batches = [world.sample(
            2, 8, generator=torch.Generator().manual_seed(71), with_bayes=True
        ) for _ in range(2)]
        for name in vars(batches[0]):
            torch.testing.assert_close(getattr(batches[0], name), getattr(batches[1], name))
        self.assertEqual(batches[0].tokens.shape, (2, 8, 9))
        for codebook in (torch.ones(2), torch.zeros(2, 3), torch.ones(2, 1)):
            with self.subTest(codebook=codebook), self.assertRaises(ValueError):
                Case2bWorld(scalar, scalar, 1.0, codebook)


if __name__ == "__main__":
    unittest.main()
