"""Fixed decay preserves input-dependent writes and learnable transition bias."""

import copy
import unittest
from unittest.mock import patch

import torch

from belief_routing.models.practical import mamba2


class FixedTransitionsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def block(self, *, fixed=False, chunk=4):
        return mamba2.Mamba2Block(16, d_state=3, d_conv=4, expand=2,
                                 headdim=8, chunk_size=chunk, fixed_transitions=fixed)

    def test_initialization_and_rng_unchanged(self):
        full = self.block()
        rng = torch.get_rng_state().clone()
        torch.manual_seed(23)
        fixed = self.block(fixed=True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in full.state_dict().items():
            self.assertTrue(torch.equal(value, fixed.state_dict()[key]), key)

    def test_exact_full_output_when_delta_input_weights_zero(self):
        for chunk in (None, 4):
            for dtype in (torch.float32, torch.float64):
                full = self.block(chunk=chunk).to(dtype)
                with torch.no_grad():
                    full.in_proj.weight[-full.n_heads:].zero_()
                fixed = copy.deepcopy(full)
                fixed.fixed_transitions = True
                x = torch.randn(2, 9, 16, dtype=dtype)
                self.assertTrue(torch.equal(full(x), fixed(x)))

    def test_only_decay_changes_and_is_input_independent(self):
        full = self.block()
        fixed = copy.deepcopy(full)
        fixed.fixed_transitions = True
        x = torch.randn(2, 9, 16, requires_grad=True)
        calls = []
        scan = mamba2.chunked_ssd_scan

        def record(*args):
            calls.append(args)
            return scan(*args)

        with patch.object(mamba2, "chunked_ssd_scan", record):
            full(x)
            fixed(x)
            fixed(3 * x + 2)
        self.assertFalse(torch.equal(calls[0][0], calls[1][0]))
        self.assertTrue(torch.equal(calls[1][0], calls[2][0]))
        for index in (1, 2, 3):
            self.assertTrue(torch.equal(calls[0][index], calls[1][index]))
        decay = calls[1][0].sum()
        self.assertIsNone(torch.autograd.grad(decay, x, allow_unused=True, retain_graph=True)[0])
        for gradient in torch.autograd.grad(decay, (fixed.dt_bias, fixed.A_log)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(torch.count_nonzero(gradient).item(), 0)

    def test_input_delta_still_trains_through_write(self):
        fixed = self.block(fixed=True)
        fixed(torch.randn(2, 9, 16)).square().mean().backward()
        grad = fixed.in_proj.weight.grad[-fixed.n_heads:]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(torch.count_nonzero(grad).item(), 0)


if __name__ == "__main__":
    unittest.main()
