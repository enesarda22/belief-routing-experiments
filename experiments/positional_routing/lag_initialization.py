"""The frozen embedding-preserving lag-16 start for Case 2.a RoPE."""

import math

import torch


@torch.no_grad()
def initialize_lag_head(model, cfg):
    """Fit a constant carrier; initialize only the first head's Q and K."""
    spec = cfg["transformer"]["uniform_initialization"]
    if (spec["layer"], spec["head"]) != (0, 0):
        raise ValueError("Only the first head of the first layer is initialized")
    attn, norm = model.blocks[0].attn, model.blocks[0].norm1
    dim, lag = attn.head_dim, spec["lag"]
    if attn.L <= lag or dim < 2 or dim % 2:
        raise ValueError("Initialize the even-dimensional RoPE head at parent L256")

    # All current-arm / absent-or-negative-or-positive-feedback combinations.
    arms = cfg["task"]["arms"]
    tokens = torch.zeros(3 * arms, 2 * arms + 2, dtype=torch.float64)
    tokens[torch.arange(3 * arms), torch.arange(3 * arms) % arms] = 1
    tokens[arms:2 * arms, -2:] = torch.tensor([-1., 1.])
    tokens[2 * arms:, -2:] = torch.tensor([1., 1.])
    embedded = torch.nn.functional.linear(
        tokens, model.emb.weight.double(), model.emb.bias.double())
    hidden = embedded / (embedded.square().mean(-1, keepdim=True) + norm.eps).sqrt()
    hidden *= norm.scale.double()
    carrier = torch.linalg.lstsq(
        hidden, torch.ones(len(hidden), dtype=torch.float64), driver="gelsd").solution

    # Set the ideal target-versus-adjacent logit gap, not an attention-mass target.
    frequencies = attn.theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    gain = spec["adjacent_logit_gap"] / (1 - frequencies.cos().mean().item())
    amplitude = math.sqrt(gain * math.sqrt(dim) / len(frequencies))
    key = torch.stack((torch.ones_like(frequencies), torch.zeros_like(frequencies)), -1).flatten()
    query = torch.stack(((lag * frequencies).cos(), -(lag * frequencies).sin()), -1).flatten()
    attn.Wq.weight[:dim].copy_(amplitude * torch.outer(query, carrier))
    attn.Wk.weight[:dim].copy_(amplitude * torch.outer(key, carrier))
    actual_hidden = norm(model.emb(tokens.to(model.emb.weight.dtype))).double()
    projection = actual_hidden @ carrier
    return {"hint_applied": True, "lag": lag, "gain": gain,
            "adjacent_logit_gap": spec["adjacent_logit_gap"],
            "carrier_norm": carrier.norm().item(),
            "projection_rmse": (projection - 1).square().mean().sqrt().item(),
            "projection_min": projection.min().item(),
            "projection_max": projection.max().item()}
