"""Input dimensions and state-channel initialization for logistic routing."""
import copy
import math
import torch
import task
from belief_routing.models.practical.content_routing import (
    MambaStack, mamba_master, mamba_model, transformer_mechanism_model,
    _portable_state, _nested_mamba_state, _projection_slices,
)


MAX_STATE = 128

def dimension(R, cfg):
    value = int(task.staggered_spans(int(cfg["task"]["arms"]), int(R), cfg)["total"])
    assert value == {8: 37, 16: 41, 32: 47, 64: 53, 128: 65}[int(R)]
    return value


def mamba_spec(cfg):
    spec = copy.deepcopy(cfg["mechanism_heatmaps"]["mamba2"])
    assert spec["nested_initialization_from_d_state"] == 32
    assert (spec["d_model"], spec["d_inner"], spec["headdim"]) == (64, 128, 8)
    return spec


def extended_master(cell, d_in, cfg, spec):
    """Initialize additional state rows in a separate RNG namespace."""
    assert spec["nested_initialization_from_d_state"] == 32
    base_cell = dict(cell, Hd=4096, d_conv=1)
    canonical = mamba_master(base_cell, d_in, cfg, spec)
    expanded = {}
    for name, tensor in canonical.items():
        if not name.endswith("in_proj.weight"):
            expanded[name] = tensor.clone()
            continue
        layer = int(name.split(".")[1])
        slices = _projection_slices(128, 32, 16)
        # Separate fixed RNG namespaces for B and C; no global RNG consumption.
        appended = []
        for part_index in range(2):
            generator = torch.Generator().manual_seed(
                spec["state_row_seed_base"] + int(cell["initialization"])
                + 100000000 * layer + 10000000 * part_index)
            rows = torch.empty(MAX_STATE - 32, 64)
            rows.uniform_(-1 / math.sqrt(64), 1 / math.sqrt(64), generator=generator)
            appended.append(rows)
        pieces = []
        for part in ("z", "x", "B", "C", "dt"):
            rows = tensor[slices[part]]
            if part in ("B", "C"):
                rows = torch.cat((rows, appended[0 if part == "B" else 1]), dim=0)
            pieces.append(rows)
        expanded[name] = torch.cat(pieces).contiguous()
    # Convolution tensors are reconstructed as causal identity by nesting.
    return expanded
