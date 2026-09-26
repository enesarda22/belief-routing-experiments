"""CPU checks for the rotary attention used in practical Case 2."""

import unittest

import torch

from belief_routing.models.practical import TransformerBlockModel, TransformerLinearBlockModel
from belief_routing.models.practical.rope import apply_rotary_qk


class RotaryAttentionTests(unittest.TestCase):
    def test_rotary_settings_do_not_change_parameter_initialization(self):
        for cls in (TransformerBlockModel, TransformerLinearBlockModel):
            torch.manual_seed(17)
            model = cls(d_model=10, n_heads=2, L=7, d_hidden=40,
                        n_layers=2, d_in=3, d_out=1)
            common = {name: value.detach().clone() for name, value in model.named_parameters()}
            rng = torch.get_rng_state().clone()
            torch.manual_seed(17)
            model = cls(d_model=10, n_heads=2, L=7, d_hidden=40,
                        n_layers=2, d_in=3, d_out=1, rope_theta=100000,
                        rope_position_scale=64)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(common.keys(), dict(model.named_parameters()).keys())
            for name, value in model.named_parameters():
                self.assertTrue(torch.equal(value, common[name]))

    def test_odd_tail_and_single_coordinate_identity(self):
        q, k = torch.randn(2, 2, 7, 5), torch.randn(2, 2, 7, 5)
        qr, kr = apply_rotary_qk(q, k, position_scale=64)
        self.assertTrue(torch.equal(qr[..., -1], q[..., -1]))
        self.assertTrue(torch.equal(kr[..., -1], k[..., -1]))
        one_q, one_k = q[..., :1], k[..., :1]
        qr, kr = apply_rotary_qk(one_q, one_k)
        self.assertIs(qr, one_q)
        self.assertIs(kr, one_k)

    def test_relative_positions_and_norms(self):
        q, k = torch.randn(2, 2, 7, 6, dtype=torch.float64), torch.randn(2, 2, 7, 6, dtype=torch.float64)
        q0, k0 = apply_rotary_qk(q, k, position_scale=64)
        q1, k1 = apply_rotary_qk(q, k, position_offset=37, position_scale=64)
        torch.testing.assert_close(q0.square().sum(-1), q.square().sum(-1))
        torch.testing.assert_close(q0 @ k0.transpose(-1, -2),
                                   q1 @ k1.transpose(-1, -2))

    def test_window_matches_explicit_attention(self):
        for cls in (TransformerBlockModel, TransformerLinearBlockModel):
            for width in (2, 8, 10):
                torch.manual_seed(19)
                model = cls(d_model=width, n_heads=2, L=3, d_hidden=4 * width,
                            n_layers=1, d_in=3, d_out=1, rope_theta=100000,
                            rope_position_scale=64).double()
                attn = model.blocks[0].attn
                x = torch.randn(2, 7, width, dtype=torch.float64, requires_grad=True)
                batch, length, _ = x.shape
                h, d = attn.n_heads, attn.head_dim
                q, k, v = [projection(x).view(batch, length, h, d).transpose(1, 2)
                           for projection in (attn.Wq, attn.Wk, attn.Wv)]
                q, k = apply_rotary_qk(q, k, theta=100000, position_scale=64)
                out = []
                for t in range(length):
                    first = max(0, t - attn.L + 1)
                    scores = (q[:, :, t, None] * k[:, :, first:t + 1]).sum(-1) / d**0.5
                    weights = scores if attn.linear else scores.softmax(-1)
                    out.append((weights[..., None] * v[:, :, first:t + 1]).sum(-2))
                expected = attn.Wo(torch.stack(out, dim=2).transpose(1, 2).reshape(batch, length, width))
                actual = attn(x)
                torch.testing.assert_close(actual, expected)
                inputs = (x, *attn.parameters())
                a = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
                b = torch.autograd.grad(expected.square().sum(), inputs)
                for left, right in zip(a, b):
                    torch.testing.assert_close(left, right)


if __name__ == '__main__':
    unittest.main()
