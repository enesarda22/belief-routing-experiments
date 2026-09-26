"""Small equation and online-causality checks for the positional world."""

import unittest

import torch

from belief_routing.worlds import Case2aWorld


class Case2aTests(unittest.TestCase):
    def test_routed_equations_tokens_and_unmatched_targets(self) -> None:
        sigma_x = torch.tensor([[1.5, 0.3], [0.3, 0.8]], dtype=torch.float64)
        sigma_theta = torch.tensor([[0.9, -0.2], [-0.2, 1.2]], dtype=torch.float64)
        batch_size, horizon, variance = 2, 5, 0.4
        for lag in (1, 2, 4, 5, 6):
            with self.subTest(lag=lag):
                world = Case2aWorld(sigma_x, sigma_theta, variance, route_lag=lag)
                batch = world.sample(
                    batch_size, horizon, generator=torch.Generator().manual_seed(11)
                )
                # Replay the independent draws to check y_s = x_(s-K)^T theta + eps_s.
                generator = torch.Generator().manual_seed(11)
                x = torch.randn(
                    batch_size, horizon + 1, 2, dtype=torch.float64, generator=generator
                ) @ torch.linalg.cholesky(sigma_x).T
                theta = torch.randn(
                    batch_size, 2, dtype=torch.float64, generator=generator
                ) @ torch.linalg.cholesky(sigma_theta).T
                noise = torch.randn(
                    batch_size, horizon + 1, dtype=torch.float64, generator=generator
                ) * variance**0.5
                expected_y = torch.zeros_like(noise)
                for s in range(lag + 1, horizon + 2):
                    expected_y[:, s - 1] = (x[:, s - lag - 1] * theta).sum(-1) + noise[:, s - 1]
                torch.testing.assert_close(batch.regressors, x)
                torch.testing.assert_close(batch.observations, expected_y)
                self.assertEqual(batch.tokens.shape, (batch_size, horizon, 5))
                self.assertIsNone(batch.bayes)
                torch.testing.assert_close(batch.tokens[..., :2], x[:, 1:])
                torch.testing.assert_close(batch.tokens[..., 2], expected_y[:, :-1])
                torch.testing.assert_close(batch.tokens[..., 3:], x[:, :-1])
                torch.testing.assert_close(batch.targets, expected_y[:, 1:])
                torch.testing.assert_close(
                    batch.matched_target_mask, torch.arange(1, horizon + 1) >= lag
                )
                self.assertEqual(int(batch.matched_target_mask.sum()), max(horizon - lag + 1, 0))
                self.assertEqual(int(torch.count_nonzero(batch.targets[:, ~batch.matched_target_mask])), 0)

    def test_online_bayes_reference_and_future_response_causality(self) -> None:
        sigma_x = torch.tensor([[1.5, 0.3], [0.3, 0.8]], dtype=torch.float64)
        sigma_theta = torch.tensor([[0.9, -0.2], [-0.2, 1.2]], dtype=torch.float64)
        batch_size, horizon, variance = 2, 7, 0.4
        for lag in (1, 3, 4, 7, 8):
            with self.subTest(lag=lag):
                world = Case2aWorld(sigma_x, sigma_theta, variance, route_lag=lag)
                batch = world.sample(
                    batch_size, horizon,
                    generator=torch.Generator().manual_seed(29), with_bayes=True,
                )
                precision = torch.linalg.inv(sigma_theta).expand(batch_size, 2, 2).clone()
                natural = torch.zeros(batch_size, 2, dtype=torch.float64)
                expected = torch.zeros(batch_size, horizon, dtype=torch.float64)
                for t in range(1, horizon + 1):
                    if t > lag:
                        arrived_x = batch.regressors[:, t - lag - 1]
                        arrived_y = batch.observations[:, t - 1]
                        precision += arrived_x[:, :, None] * arrived_x[:, None, :] / variance
                        natural += arrived_x * arrived_y[:, None] / variance
                    if t + 1 > lag:
                        posterior = torch.linalg.solve(precision, natural[..., None]).squeeze(-1)
                        expected[:, t - 1] = (batch.regressors[:, t - lag] * posterior).sum(-1)
                torch.testing.assert_close(batch.bayes, expected)
                self.assertEqual(int(torch.count_nonzero(batch.bayes[:, :lag])), 0)

                # y_(t+1) and later are unseen at time t, including the final target.
                for t in range(1, horizon + 1):
                    changed = batch.observations.clone()
                    changed[:, t:] += 100.0
                    changed_bayes = world._bayes_predictions(batch.regressors, changed)
                    torch.testing.assert_close(changed_bayes[:, :t], batch.bayes[:, :t])


if __name__ == "__main__":
    unittest.main()
