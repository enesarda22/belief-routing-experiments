"""Models and paired initializations shared by the content-routing suites."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from belief_routing.models.practical.mamba2 import Mamba2Block, RMSNorm as MambaRMSNorm, chunked_ssd_scan
from belief_routing.models.practical.transformer import TransformerBlockModel
from belief_routing.models.practical import TransformerLinearBlockModel

class ReadSelectiveBlock(Mamba2Block):
    """Linear writes and fixed transitions, with nonlinear reads and gating."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        heads, head_dim = self.n_heads, self.headdim
        state, groups = self.d_state, self.ngroups
        projected = self.in_proj(x)
        z, x_inner, B, C, _ = torch.split(
            projected,
            [self.d_inner, self.d_inner, groups * state, groups * state, heads],
            dim=-1,
        )
        conv_input = torch.cat([x_inner, B, C], dim=-1).transpose(1, 2)
        conv_raw = self.conv1d(conv_input)[:, :, :length].transpose(1, 2)
        conv_sharp = F.silu(conv_raw)
        x_sharp, _, C_sharp = torch.split(
            conv_sharp, [self.d_inner, groups * state, groups * state], dim=-1)
        x_raw, B_raw, _ = torch.split(
            conv_raw, [self.d_inner, groups * state, groups * state], dim=-1)

        x_skip = x_sharp
        x_write = x_raw / 2
        B, C = B_raw / 2, C_sharp
        dt_fixed = F.softplus(self.dt_bias).view(1, 1, heads).expand(batch, length, heads)

        B = B.view(batch, length, groups, state).repeat_interleave(heads // groups, dim=2)
        C = C.view(batch, length, groups, state).repeat_interleave(heads // groups, dim=2)
        x_write_heads = x_write.view(batch, length, heads, head_dim)
        x_skip_heads = x_skip.view(batch, length, heads, head_dim)
        log_a = dt_fixed * (-torch.exp(self.A_log)).view(1, 1, heads)
        value = dt_fixed.unsqueeze(-1) * x_write_heads
        if self.chunk_size < length:
            output = chunked_ssd_scan(log_a, value, B, C, self.chunk_size)
        else:
            log_g = log_a.cumsum(dim=1)
            log_diff = log_g.unsqueeze(2) - log_g.unsqueeze(1)
            causal = torch.tril(torch.ones(
                length, length, device=x.device, dtype=torch.bool)).view(1, length, length, 1)
            weight = log_diff.masked_fill(~causal, float("-inf")).exp()
            BC = torch.einsum("bthN,bshN->btsh", C, B)
            output = torch.einsum("btsh,bshp->bthp", weight * BC, value)
        skip = self.D.view(1, 1, heads, 1) * x_skip_heads
        output = (output + skip).reshape(batch, length, self.d_inner)
        output = output * F.silu(z)
        return self.out_proj(self.norm(output))


class MambaStack(nn.Module):
    def __init__(self, d_in: int, d_state: int, d_conv: int, full: bool,
                 spec: dict, d_out: int):
        super().__init__()
        d_model = int(spec["d_model"])
        depth = int(spec["layers"])
        self.inp = nn.Linear(d_in, d_model, bias=True)
        self.pre = nn.ModuleList([MambaRMSNorm(d_model) for _ in range(depth)])
        block = Mamba2Block if full else ReadSelectiveBlock
        self.blocks = nn.ModuleList([
            block(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2,
                headdim=int(spec["headdim"]), ngroups=1,
                chunk_size=int(spec["chunk_size"]),
            ) for _ in range(depth)
        ])
        self.norm_out = MambaRMSNorm(d_model)
        self.readout = nn.Linear(d_model, d_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.inp(tokens)
        for norm, block in zip(self.pre, self.blocks):
            hidden = hidden + block(norm(hidden))
        return self.readout(self.norm_out(hidden))


def build_transformer(mechanism: str, context: int, width: int, d_in: int,
                      d_out: int, spec: dict, rope: dict) -> nn.Module:
    kwargs = dict(d_model=width, n_heads=int(spec["heads"]), L=context,
                  d_hidden=4 * width, n_layers=int(spec["layers"]),
                  d_in=d_in, d_out=d_out, rope_theta=rope["theta"],
                  rope_position_scale=rope["position_scale"], rope_rotary_dim=rope["rotary_dim"])
    if mechanism == "softmax":
        return TransformerBlockModel(**kwargs)
    if mechanism == "linear":
        return TransformerLinearBlockModel(**kwargs)
    raise ValueError(mechanism)


def _portable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().contiguous().clone()
            for name, value in model.state_dict().items()}


def transformer_mechanism_model(cell: dict, d_in: int, cfg: dict,
                                device: torch.device) -> nn.Module:
    spec = cfg["mechanism_heatmaps"]["transformer"]
    torch.manual_seed(cell["initialization"])
    model = build_transformer(
        cell["mechanism"], cell["L"], cell["Hd"], d_in,
        1 + cfg["task"]["arms"], spec, cfg["transformer_training"]["rope"]).to(device)
    return model


def _projection_slices(d_inner: int, d_state: int, n_heads: int) -> dict[str, slice]:
    return {
        "z": slice(0, d_inner),
        "x": slice(d_inner, 2 * d_inner),
        "B": slice(2 * d_inner, 2 * d_inner + d_state),
        "C": slice(2 * d_inner + d_state, 2 * d_inner + 2 * d_state),
        "dt": slice(2 * d_inner + 2 * d_state,
                    2 * d_inner + 2 * d_state + n_heads),
    }


def _nested_mamba_state(source: dict[str, torch.Tensor], target: dict[str, torch.Tensor],
                        d_state: int, max_state: int, spec: dict) -> dict[str, torch.Tensor]:
    d_inner = int(spec["d_inner"])
    n_heads = d_inner // int(spec["headdim"])
    source_proj = _projection_slices(d_inner, max_state, n_heads)
    result = {}
    for name, template in target.items():
        if name.endswith("conv1d.weight"):
            value = torch.zeros_like(template)
            value[:, 0, -1] = 1.0
            result[name] = value.contiguous()
        elif name.endswith("conv1d.bias"):
            result[name] = torch.zeros_like(template)
        elif name.endswith("in_proj.weight"):
            pieces = []
            for part in ("z", "x", "B", "C", "dt"):
                rows = source[name][source_proj[part]]
                if part in ("B", "C"):
                    rows = rows[:d_state]
                pieces.append(rows)
            result[name] = torch.cat(pieces).clone().contiguous()
        else:
            if name not in source or source[name].shape != template.shape:
                raise RuntimeError(f"cannot nest Mamba tensor {name}")
            result[name] = source[name].clone().contiguous()
    return result


def mamba_master(cell: dict, d_in: int, cfg: dict,
                 spec: dict) -> dict[str, torch.Tensor]:
    """Nest state channels in a shared master; convolutions start at identity."""
    d_state = max(1, cell["Hd"] // int(spec["d_inner"]))
    max_state = int(spec["nested_initialization_from_d_state"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cell["initialization"])
        canonical_model = MambaStack(
            d_in, max_state, 1, True, spec, 1 + cfg["task"]["arms"])
        with torch.no_grad():
            generator = torch.Generator().manual_seed(
                int(spec["A_log_seed_base"]) + cell["initialization"])
            canonical_model.blocks[0].A_log.copy_(torch.log(
                1.0 + 15.0 * torch.rand(canonical_model.blocks[0].n_heads,
                                        generator=generator)))
            a_log = math.log(0.002)
            dt = -math.log(float(spec["layer2_initial_retention"])) / math.exp(a_log)
            canonical_model.blocks[1].dt_bias.fill_(math.log(math.expm1(dt)))
            canonical_model.blocks[1].A_log.fill_(a_log)
            block = canonical_model.blocks[1]
            lo = 2 * block.d_inner + 2 * block.ngroups * block.d_state
            block.in_proj.weight[lo:lo + block.n_heads].zero_()
        canonical = _portable_state(canonical_model)
        target = _portable_state(MambaStack(
            d_in, d_state, cell["d_conv"], True, spec, 1 + cfg["task"]["arms"]))
    return _nested_mamba_state(canonical, target, d_state, max_state, spec)


def mamba_model(cell: dict, d_in: int, cfg: dict,
                spec: dict, device: torch.device) -> nn.Module:
    model = MambaStack(
        d_in, max(1, cell["Hd"] // int(spec["d_inner"])), cell["d_conv"],
        cell["mechanism"] != "ablated", spec, 1 + cfg["task"]["arms"],
    )
    state = mamba_master(cell, d_in, cfg, spec)
    if cell["Hd"] < 128:
        # Below Hd=128, d_state stays 1 and we take unrescaled inner-channel prefixes.
        inner, heads = cell["Hd"], cell["Hd"] // 8
        blocks = []
        for _ in model.blocks:
            block = Mamba2Block(d_model=inner // 2, d_state=1, d_conv=1,
                                expand=2, headdim=8, ngroups=1, chunk_size=32)
            block.d_model = 64
            block.in_proj = nn.Linear(64, 2 * inner + 2 + heads, bias=False)
            block.out_proj = nn.Linear(inner, 64, bias=False)
            blocks.append(block)
        model.blocks = nn.ModuleList(blocks)
        for name, value in state.items():
            if name.endswith("in_proj.weight"):
                value = torch.cat([value[:inner], value[128:128 + inner],
                                   value[256:258], value[258:258 + heads]])
            elif name.endswith(("conv1d.weight", "conv1d.bias")):
                value = torch.cat([value[:inner], value[128:130]])
            elif name.endswith(("A_log", "dt_bias", ".D")):
                value = value[:heads]
            elif name.startswith("blocks.") and name.endswith("norm.weight"):
                value = value[:inner]
            elif name.endswith("out_proj.weight"):
                value = value[:, :inner]
            state[name] = value.clone().contiguous()
    model.load_state_dict(state, strict=True)
    if cell["mechanism"] == "fixed_transitions":
        for block in model.blocks:
            block.fixed_transitions = True
    return model.to(device)
