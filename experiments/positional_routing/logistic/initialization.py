"""One-time lag hints. All model parameters remain trainable."""

import math

import torch


def geometry(head_dim):
    """The signed-spectrum rule at head widths 4, 8, 16, and 32.

    Normalize the absolute worst margin, without changing its sign. At width 4
    the signed margin is negative: the initialization does not isolate lag 16.
    """
    if head_dim not in (4, 8, 16, 32):
        raise ValueError("Unsupported head dimension")
    m = head_dim // 2
    frequencies = [10000.0 ** (-2 * j / head_dim) for j in range(m)]
    coefficients = [1.0] * (m - 1) + [-float(m - 1)]
    kernel = [math.fsum(a * math.cos(w * (ell - 16))
                        for a, w in zip(coefficients, frequencies)) for ell in range(256)]
    margin = min(kernel[16] - value for ell, value in enumerate(kernel) if ell != 16)
    return {"frequencies": frequencies, "coefficients": coefficients,
            "signed_margin": margin, "logit_scale": 8.0 / abs(margin)}


def calibration_tokens(cfg):
    arms = cfg["task"]["arms"]
    magnitudes = (0.5, 0.75, 1.0, 1.25, 1.5)
    contexts = torch.tensor(tuple(-x for x in reversed(magnitudes)) + magnitudes,
                            dtype=torch.float64)
    combinations = torch.cartesian_prod(torch.arange(arms), torch.arange(3), torch.arange(10))
    arm, feedback, context = combinations.unbind(1)
    tokens = torch.zeros(len(combinations), 2 * arms + 3, dtype=torch.float64)
    tokens[torch.arange(len(tokens)), arm] = 1
    tokens[:, 2 * arms] = torch.where(feedback == 1, -1., (feedback == 2).double())
    tokens[:, 2 * arms + 1] = (feedback > 0).double()
    tokens[:, 2 * arms + 2] = contexts[context]
    return tokens


@torch.no_grad()
def initialize_lag_head(model, cfg):
    attn, norm = model.blocks[0].attn, model.blocks[0].norm1
    if attn.L != 256 or attn.theta != 10000.0 or attn.position_scale != 1.0:
        raise ValueError("Apply the hint once at L=256 with unscaled RoPE")
    dim, design = attn.head_dim, geometry(attn.head_dim)
    tokens = calibration_tokens(cfg)
    embedded = torch.nn.functional.linear(tokens, model.emb.weight.detach().cpu().double(),
                                         model.emb.bias.detach().cpu().double())
    hidden = embedded / (embedded.square().mean(-1, keepdim=True) + norm.eps).sqrt()
    hidden *= norm.scale.detach().cpu().double()
    carrier = torch.linalg.lstsq(hidden, torch.ones(len(hidden), dtype=torch.float64),
                                 driver="gelsd").solution
    frequencies = torch.tensor(design["frequencies"], dtype=torch.float64)
    coefficients = torch.tensor(design["coefficients"], dtype=torch.float64)
    amplitude = (design["logit_scale"] * math.sqrt(dim) * coefficients.abs()).sqrt()
    query = torch.stack(((16 * frequencies).cos(), -(16 * frequencies).sin()), -1)
    query *= (amplitude * coefficients.sign()).unsqueeze(-1)
    key = torch.stack((amplitude, torch.zeros_like(amplitude)), -1)
    attn.Wq.weight[:dim].copy_(torch.outer(query.flatten(), carrier))
    attn.Wk.weight[:dim].copy_(torch.outer(key.flatten(), carrier))


@torch.no_grad()
def initialize_mamba_lag(model, cfg):
    """Replace only first-layer identity taps; retain identity below support."""
    conv, lag = model.layers[0].conv1d, cfg["task"]["delay"]
    if conv.weight.shape[-1] > lag:
        conv.weight.zero_()
        conv.weight[:, 0, -1] = 1 / math.sqrt(2)
        conv.weight[:, 0, -1 - lag] = 1 / math.sqrt(2)
