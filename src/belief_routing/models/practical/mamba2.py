"""Small pure-PyTorch Mamba-2 used in the practical-model experiments."""

from __future__ import annotations

import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * x / rms


def chunked_ssd_scan(
    la: torch.Tensor,
    V: torch.Tensor,
    B_h: torch.Tensor,
    C_h: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Mamba-2 SSD scan with chunked intra-/inter-chunk decomposition.

    Computes the structured state-space duality scan in pure PyTorch.
    Memory ``O(B * T * H * P * N / chunk_size + B * chunk_size^2 * H)``
    instead of the dense scan's ``O(B * T^2 * H + B * T * H * P * N)``.

    Parameters
    ----------
    la : ``(B, T, H)``
        Per-step log-gate ``dt * A`` (negative).
    V : ``(B, T, H, P)``
        Per-step value, e.g. ``dt * x_inner``.
    B_h, C_h : ``(B, T, H, N)``
        State-projection vectors.
    chunk_size : int
        Number of time steps per chunk.  Smaller -> less memory, larger ->
        more cumsum-style vectorisation.

    Returns
    -------
    y : ``(B, T, H, P)``
    """
    B, T, H, P = V.shape
    N = B_h.shape[-1]
    y = torch.empty(B, T, H, P, device=V.device, dtype=V.dtype)
    h_prev = torch.zeros(B, H, P, N, device=V.device, dtype=V.dtype)
    for t0 in range(0, T, chunk_size):
        t1 = min(t0 + chunk_size, T)
        cs = t1 - t0
        la_c = la[:, t0:t1]
        V_c = V[:, t0:t1]
        Bh_c = B_h[:, t0:t1]
        Ch_c = C_h[:, t0:t1]

        # Intra-chunk cumulative log-gate and causal weight matrix.
        log_g = la_c.cumsum(dim=1)                                 # (B, cs, H)
        log_diff = log_g.unsqueeze(2) - log_g.unsqueeze(1)         # (B, cs, cs, H)
        causal = torch.tril(
            torch.ones(cs, cs, device=V.device, dtype=torch.bool)
        ).view(1, cs, cs, 1)
        log_diff = log_diff.masked_fill(~causal, float("-inf"))
        weight = log_diff.exp()                                     # (B, cs, cs, H)
        BC = torch.einsum("btiN,bsiN->btsi", Ch_c, Bh_c)            # (B, cs, cs, H)
        M = weight * BC                                              # (B, cs, cs, H)
        y_intra = torch.einsum("btsi,bsip->btip", M, V_c)           # (B, cs, H, P)

        # Inter-chunk contribution: y_inter[t] = exp(log_g[t]) * (C_t . h_prev).
        # (C_t . h_prev)[h, p] = sum_N C_t[h, N] * h_prev[h, p, N].
        Cs_h = torch.einsum("btiN,biPN->btiP", Ch_c, h_prev)        # (B, cs, H, P)
        G_t = log_g.exp().unsqueeze(-1)                             # (B, cs, H, 1)
        y_inter = G_t * Cs_h
        y[:, t0:t1] = y_intra + y_inter

        # Propagate state to end of chunk.
        log_g_end = log_g[:, -1]                                    # (B, H)
        log_w = log_g_end.unsqueeze(1) - log_g                      # (B, cs, H)
        w = log_w.exp().unsqueeze(-1).unsqueeze(-1)                 # (B, cs, H, 1, 1)
        b_outer = V_c.unsqueeze(-1) * Bh_c.unsqueeze(-2)            # (B, cs, H, P, N)
        chunk_contrib = (w * b_outer).sum(dim=1)                    # (B, H, P, N)
        G_end = log_g_end.exp().unsqueeze(-1).unsqueeze(-1)         # (B, H, 1, 1)
        h_prev = G_end * h_prev + chunk_contrib
    return y


class Mamba2Block(nn.Module):
    """A single Mamba-2 layer (no residual wrapper).

    ``chunk_size`` enables the chunked SSD scan: when set to an int, the
    layer runs the chunked algorithm (linear memory in ``T``).  When
    ``None`` (default), the dense scan is used.  For verification, the
    two should agree to FP32 tolerance.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        chunk_size: int | None = None,
        fixed_transitions: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0, "d_inner must be a multiple of headdim"
        self.headdim = headdim
        self.n_heads = self.d_inner // headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.fixed_transitions = fixed_transitions

        in_dim = (
            2 * self.d_inner          # z + x_inner
            + 2 * ngroups * d_state   # B, C
            + self.n_heads            # dt
        )
        self.in_proj = nn.Linear(d_model, in_dim, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner + 2 * ngroups * d_state,
            out_channels=self.d_inner + 2 * ngroups * d_state,
            kernel_size=d_conv,
            groups=self.d_inner + 2 * ngroups * d_state,
            padding=d_conv - 1,
        )

        # dt bias initialized so that initial dt is uniform in [dt_min, dt_max]
        dt = torch.exp(
            torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

        # A is parameterized as -exp(A_log), so A < 0
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.n_heads + 1).float()))
        self.D = nn.Parameter(torch.ones(self.n_heads))

        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H = self.n_heads
        P = self.headdim
        N = self.d_state
        G = self.ngroups

        # 1. Project to (z, x_inner, B_, C_, dt_pre)
        proj = self.in_proj(x)
        z, x_inner, B_, C_, dt_pre = torch.split(
            proj,
            [self.d_inner, self.d_inner, G * N, G * N, H],
            dim=-1,
        )

        # 2. Conv1d on the concatenation (x_inner, B_, C_)
        conv_in = torch.cat([x_inner, B_, C_], dim=-1).transpose(1, 2)
        conv_out = self.conv1d(conv_in)[:, :, :T].transpose(1, 2)
        conv_out = torch.nn.functional.silu(conv_out)
        x_inner, B_, C_ = torch.split(
            conv_out, [self.d_inner, G * N, G * N], dim=-1
        )

        # 3. Discretize and run the parallel SSD scan
        dt = torch.nn.functional.softplus(dt_pre + self.dt_bias)  # (B, T, H)
        A = -torch.exp(self.A_log)                                # (H,) < 0
        B_ = B_.view(B, T, G, N)
        C_ = C_.view(B, T, G, N)
        x_heads = x_inner.view(B, T, H, P)
        assert H % G == 0
        heads_per_group = H // G
        # Broadcast B, C from groups to heads (H must be a multiple of G).
        B_h = B_.repeat_interleave(heads_per_group, dim=2)  # (B, T, H, N)
        C_h = C_.repeat_interleave(heads_per_group, dim=2)  # (B, T, H, N)

        log_a = dt * A.view(1, 1, H)              # (B, T, H), <= 0
        if self.fixed_transitions:
            # Keep the elementwise kernel shape equal to the input-dependent path.
            dt_fixed = torch.nn.functional.softplus(
                self.dt_bias.new_zeros((B, T, H)) + self.dt_bias)
            log_a = dt_fixed * A.view(1, 1, H)
        V = dt.unsqueeze(-1) * x_heads            # (B, T, H, P)
        if self.chunk_size is not None and self.chunk_size < T:
            y_out = chunked_ssd_scan(log_a, V, B_h, C_h, self.chunk_size)
        else:
            log_g = log_a.cumsum(dim=1)
            log_diff = log_g.unsqueeze(2) - log_g.unsqueeze(1)
            causal = torch.tril(
                torch.ones(T, T, device=x.device, dtype=torch.bool)
            ).view(1, T, T, 1)
            log_diff = log_diff.masked_fill(~causal, float("-inf"))
            weight = log_diff.exp()
            BC = torch.einsum("bthN,bshN->btsh", C_h, B_h)
            M = weight * BC
            y_out = torch.einsum("btsh,bshp->bthp", M, V)

        # D skip connection (per-head scalar gain on x_inner)
        y_out = y_out + self.D.view(1, 1, H, 1) * x_heads
        y_out = y_out.reshape(B, T, self.d_inner)

        # 4. Gated output and projection
        y_out = y_out * torch.nn.functional.silu(z)
        y_out = self.norm(y_out)
        return self.out_proj(y_out)


class Mamba2RegressionModel(nn.Module):
    """Mamba-2 stack for continuous inputs and scalar regression."""

    def __init__(
        self,
        d_model: int = 8,
        d_state: int = 16,
        n_layers: int = 2,
        expand: int = 2,
        headdim: int = 4,
        ngroups: int = 1,
        d_conv: int = 4,
        chunk_size: int | None = 256,
        d_in: int = 3,
        d_out: int = 1,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.input_proj = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList(
            [
                Mamba2Block(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    ngroups=ngroups,
                    chunk_size=chunk_size,
                )
                for _ in range(n_layers)
            ]
        )
        self.layer_norms = nn.ModuleList(
            [RMSNorm(d_model) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, d_out)
        self.config = dict(
            d_model=d_model,
            d_state=d_state,
            n_layers=n_layers,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            d_conv=d_conv,
            chunk_size=chunk_size,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(z)
        for norm, layer in zip(self.layer_norms, self.layers):
            x = x + layer(norm(x))
        out = self.readout(self.norm_out(x))            # (B, T, d_out)
        return out.squeeze(-1) if self.d_out == 1 else out
