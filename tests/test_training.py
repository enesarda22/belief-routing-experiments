"""Gradient accumulation and nonfinite-loss checks."""
import copy
import unittest
import torch
from belief_routing.training import microbatched_update


class TrainingTests(unittest.TestCase):
    def test_microbatches_weight_the_last_short_slice(self):
        torch.manual_seed(42)
        full = torch.nn.Linear(3, 1).double()
        split = copy.deepcopy(full)
        x, y = torch.randn(7, 3, dtype=torch.float64), torch.randn(7, 1, dtype=torch.float64)
        opts = [torch.optim.AdamW(m.parameters(), lr=.001) for m in (full, split)]
        values = []
        for model, optimizer, size in zip((full, split), opts, (7, 3)):
            def loss(begin, end):
                return (model(x[begin:end]) - y[begin:end]).square().mean()
            values.append(microbatched_update(model, optimizer, 7, size, loss, 5))
        torch.testing.assert_close(torch.tensor(values[0]), torch.tensor(values[1]))
        for a, b in zip(full.parameters(), split.parameters()):
            torch.testing.assert_close(a, b)
        for a, b in zip(opts[0].state.values(), opts[1].state.values()):
            for key in a:
                torch.testing.assert_close(a[key], b[key])

    def test_nonfinite_loss_does_not_update_parameters(self):
        model = torch.nn.Linear(1, 1)
        before = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaises(FloatingPointError):
            microbatched_update(model, optimizer, 1, 1,
                                lambda begin, end: model(torch.ones(1, 1)).sum()*float('nan'), 5)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


if __name__ == '__main__':
    unittest.main()
