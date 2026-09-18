"""Plot distribution-wide fitted kernels with training-seed bootstrap bands.

All stored rows include lag zero; the paper-style view displays history lags.
Pointwise bands reflect training seeds, not fixed-model probe uncertainty.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from tpomdp.plotting import (
    BAYES_COLOR,
    MAMBA2_COLOR,
    COUNTER_INIT_COLOR,
    TRANSFORMER_COLOR,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOOTSTRAP_SEED = 20260808


def style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{times}",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "lines.linewidth": 1.3,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.4,
            "axes.axisbelow": True,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "savefig.dpi": 400,
            "savefig.bbox": "standard",
        }
    )


def interval(curves):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = curves[rng.integers(0, len(curves), size=(2000, len(curves)))].mean(axis=1)
    return np.quantile(samples, [.025, .975], axis=0)


def plot_limits(data):
    """Keep the nominal axes unless data or their seed bands need more room."""
    limits = {}
    for task in ("uniform", "exponential"):
        stop = 128 if task == "uniform" else 41
        lo, hi = (.0043, .0128) if task == "uniform" else (-.005, .185)
        elo, ehi = (3e-5, .006) if task == "uniform" else (7e-5, .2)
        bayes = data[f"{task}_bayes"][1:stop]
        for family in ("transformer", "mamba2", "counter_aligned"):
            values = data[f"{task}_{family}"][:, 1:stop]
            low, high = interval(values)
            lo = min(lo, float(low.min()))
            hi = max(hi, float(high.max()))
            low, high = interval(np.abs(values - bayes))
            elo = min(elo, float(low.min()) / 1.2)
            ehi = max(ehi, float(high.max()) * 1.2)
        margin = .025 * (hi - lo)
        limits[task] = ((lo - margin, hi + margin), (max(elo, 1e-9), ehi))
    return limits


def band(ax, lag, curves, color, linestyle, label, zorder=3, error=False):
    low, high = interval(curves)
    mean = curves.mean(axis=0)
    if error:
        mean, low, high = (np.maximum(a, 1e-12) for a in (mean, low, high))
    ax.plot(lag, mean, color=color, ls=linestyle, label=label, zorder=zorder)
    ax.fill_between(lag, low, high, color=color, alpha=0.16, lw=0, zorder=2)


def render(data_path: Path, output: Path) -> None:
    data = np.load(data_path)
    for task in ("uniform", "exponential"):
        for family in ("transformer", "mamba2", "counter_aligned"):
            values = data[f"{task}_{family}"]
            if values.shape != (10, 128) or not np.isfinite(values).all():
                raise ValueError("figure requires ten complete finite seed curves for every condition")
    metadata_path = data_path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        metadata_path = data_path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    profile = str(data["probe_profile"].item()) if "probe_profile" in data else None
    if metadata.get("probe_profile") != profile:
        metadata = {}
    axis_limits = metadata.get("axis_limits", plot_limits(data))
    style()
    dotted = (0, (1, 1.2))
    dashed = (0, (5, 2))
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.72), sharex="col")

    panels = [
        (
            "uniform",
            "Uniform Bayes",
            np.arange(1, 128),
            (4.3e-3, 1.28e-2),
            (3e-5, 6e-3),
            [1, 32, 64, 96, 127],
        ),
        (
            "exponential",
            "Exponential Bayes",
            np.arange(1, 41),
            (-5e-3, 1.85e-1),
            (7e-5, 2e-1),
            [1, 10, 20, 30, 40],
        ),
    ]

    for column, (task, title, lag, value_limits, error_limits, ticks) in enumerate(panels):
        value_limits, error_limits = axis_limits[task]
        stop = len(lag) + 1
        bayes = data[f"{task}_bayes"][1:stop]
        transformer = data[f"{task}_transformer"][:, 1:stop]
        mamba2 = data[f"{task}_mamba2"][:, 1:stop]
        counter = data[f"{task}_counter_aligned"][:, 1:stop]

        top = axes[0, column]
        top.plot(
            lag, bayes, color=BAYES_COLOR, ls=dashed, label="Bayes", zorder=5
        )
        band(top, lag, transformer, TRANSFORMER_COLOR, "-", "Transformer")
        band(top, lag, mamba2, MAMBA2_COLOR, "-", "Mamba-2")
        counter_color = MAMBA2_COLOR if task == "uniform" else TRANSFORMER_COLOR
        band(top, lag, counter, counter_color, dotted, "Counter-aligned init.", zorder=6)
        top.set_title(title, pad=4)
        top.set_ylim(*value_limits)
        top.set_xlim(lag[0], lag[-1])
        top.set_xticks(ticks)
        if column == 0:
            top.set_ylabel(r"$\kappa_u$")
        top.text(-0.12, 1.04, "(a)" if column == 0 else "(b)", transform=top.transAxes, fontsize=9, fontweight="bold", va="bottom")

        bottom = axes[1, column]
        for curves, color, linestyle in (
            (transformer, TRANSFORMER_COLOR, "-"),
            (mamba2, MAMBA2_COLOR, "-"),
            (counter, counter_color, dotted),
        ):
            band(bottom, lag, np.abs(curves - bayes), color, linestyle, "",
                 zorder=6 if linestyle == dotted else 3, error=True)
        bottom.set_yscale("log")
        bottom.set_ylim(*error_limits)
        bottom.set_xlim(lag[0], lag[-1])
        bottom.set_xticks(ticks)
        bottom.set_xlabel(r"Lag $u$", labelpad=2)
        if column == 0:
            bottom.set_ylabel(r"$\lvert \kappa_u-\kappa_u^{\mathrm{Bayes}}\rvert$")

    for ax in axes.flat:
        ax.set_box_aspect(0.72)

    handles = [
        Line2D([], [], color=BAYES_COLOR, ls=dashed, label="Bayes"),
        Line2D([], [], color=TRANSFORMER_COLOR, label="Transformer"),
        Line2D([], [], color=MAMBA2_COLOR, label="Mamba-2"),
        Line2D(
            [], [], color=COUNTER_INIT_COLOR, ls=dotted,
            label="Counter-aligned init.",
        ),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.985), fontsize=7.5, handlelength=1.65, handletextpad=0.35, columnspacing=0.55, borderaxespad=0)
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.14, top=0.84, hspace=0.16, wspace=0.34)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "data" / "plot_data.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "kernel_alignment.pdf")
    args = parser.parse_args()
    render(args.data, args.output)


if __name__ == "__main__":
    main()
