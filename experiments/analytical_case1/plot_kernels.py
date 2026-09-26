"""Plot held-out behavioral probes and predicted analytical Case-1 kernels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from belief_routing.plotting import (
    BAYES_COLOR,
    KERNEL_COLOR,
    KERNEL_SECOND_COLOR,
    STRUCTURE_COLOR,
)


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "kernel_data.npz"
DEFAULT_OUTPUT = HERE.parents[1] / "figures" / "analytical_case1_kernels.pdf"
MODE_COLORS = (KERNEL_COLOR, KERNEL_SECOND_COLOR)


def darken(color: str, factor: float = 0.62) -> tuple[float, float, float]:
    """Return a darker shade of a palette color without changing its hue."""
    return tuple(factor * channel for channel in to_rgb(color))


def style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{times}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.25,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.4,
            "axes.axisbelow": True,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 400,
            "savefig.bbox": "standard",
        }
    )


def draw_panel(
    axis: plt.Axes,
    lags: np.ndarray,
    estimate: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    predicted: np.ndarray,
    title: str,
    stop: int,
    shared_prediction: bool,
) -> None:
    visible = lags <= stop
    x = lags[visible]
    estimate = estimate[visible]
    low = low[visible]
    high = high[visible]
    predicted = predicted[visible]

    for mode, color in enumerate(MODE_COLORS):
        axis.fill_between(
            x,
            low[:, mode, mode],
            high[:, mode, mode],
            color=color,
            alpha=0.17,
            linewidth=0,
            zorder=1,
        )
        axis.plot(
            x,
            estimate[:, mode, mode],
            color=color,
            linewidth=0.75,
            zorder=2,
        )

    if shared_prediction:
        # The two attention modes have the same predicted kernel.
        axis.plot(
            x,
            predicted[:, 0, 0],
            color=BAYES_COLOR,
            linestyle="--",
            linewidth=0.95,
            zorder=4,
        )
    else:
        for mode, color in enumerate(MODE_COLORS):
            axis.plot(
                x,
                predicted[:, mode, mode],
                color=darken(color),
                linestyle="--",
                linewidth=0.95,
                zorder=4,
            )

    axis.axhline(0, color=STRUCTURE_COLOR, alpha=0.5, linewidth=0.55, zorder=0)
    axis.set_title(title, pad=3)
    axis.set_xlabel(r"Lag $u$", labelpad=2)
    axis.set_xlim(1, stop)


def render(data_path: Path, output: Path) -> None:
    data = np.load(data_path)
    lags = data["probe_lags"]
    style()
    figure, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    draw_panel(
        axes[0],
        lags,
        data["attention_probe_kernel"],
        data["attention_probe_low"],
        data["attention_probe_high"],
        data["attention_target"],
        r"$\mathcal{F}_{\mathrm{att}}(1,2,1,L^\star)$",
        260,
        True,
    )
    draw_panel(
        axes[1],
        lags,
        data["ssm_probe_kernel"],
        data["ssm_probe_low"],
        data["ssm_probe_high"],
        data["ssm_target"],
        r"$\mathcal{F}_{\mathrm{SSM}}(1,2,1,1)$",
        int(lags[-1]),
        False,
    )

    axes[0].set_ylabel(r"$\kappa_{u,i}$", labelpad=2)
    axes[0].set_yticks([0.0, 0.005])
    axes[1].set_yticks([0.0, 0.005, 0.010])
    axes[0].text(
        -0.16, 1.04, "(a)", transform=axes[0].transAxes,
        fontsize=9.5, fontweight="bold", va="bottom"
    )
    axes[1].text(
        -0.16, 1.04, "(b)", transform=axes[1].transAxes,
        fontsize=9.5, fontweight="bold", va="bottom"
    )

    legend = [
        Line2D(
            [], [], color=MODE_COLORS[0], label=r"$\lambda_1=1$"
        ),
        Line2D(
            [], [], color=MODE_COLORS[1], label=r"$\lambda_2=4$"
        ),
        Line2D([], [], color=STRUCTURE_COLOR, label="Trained"),
        Line2D(
            [], [], color=BAYES_COLOR, linestyle="--", linewidth=0.95,
            label="Predicted"
        ),
    ]
    figure.legend(
        handles=legend,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        bbox_to_anchor=(0.5, 0.995),
        borderpad=0.24,
        handlelength=1.55,
        handletextpad=0.35,
        columnspacing=0.75,
        labelspacing=0.25,
    )
    for axis in axes:
        axis.set_box_aspect(0.72)
    figure.subplots_adjust(
        left=0.17, right=0.985, bottom=0.22, top=0.68, wspace=0.34
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"))
    plt.close(figure)
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.data, args.output)


if __name__ == "__main__":
    main()
