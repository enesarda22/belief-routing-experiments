"""Plot the analytical Case-1 context-length validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belief_routing.plotting import CONTEXT_HORIZON_COLORS


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "plot_data.json"
DEFAULT_OUTPUT = HERE.parents[1] / "figures" / "analytical_case1_lstar.pdf"

# Horizon colors and redundant markers.
HORIZON_STYLE = {
    512: (CONTEXT_HORIZON_COLORS[512], "o"),
    1024: (CONTEXT_HORIZON_COLORS[1024], "s"),
    2048: (CONTEXT_HORIZON_COLORS[2048], "D"),
    4096: (CONTEXT_HORIZON_COLORS[4096], "h"),
}


def style() -> None:
    """Use the typography and visual language of the paper's Case-1 figure."""
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{times}",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.1,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.4,
            "axes.axisbelow": True,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 400,
            "savefig.bbox": "standard",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())

    style()
    width, height = 205.92, 97.6  # final printed points
    figure = plt.figure(figsize=(width / 72, height / 72))
    axis = figure.add_axes([26 / width, 24 / height, (width - 32) / width, (height - 28) / height])
    for horizon in data["horizons"]:
        if horizon not in HORIZON_STYLE:
            raise ValueError(f"No plotting style is defined for T={horizon}")
        color, marker = HORIZON_STYLE[horizon]
        rows = [row for row in data["groups"] if row["horizon"] == horizon]
        x = [row["realized_ratio"] for row in rows]
        scale = math.sqrt(horizon)
        y = [min(row["seed_regrets"]) / scale for row in rows]
        axis.plot(
            x,
            y,
            color=color,
            marker=marker,
            markersize=3.2,
            markeredgewidth=0.55,
            label=rf"$T={horizon}$",
        )

    axis.set_xscale("log", base=2)
    axis.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    axis.set_xticklabels([r"$1/4$", r"$1/2$", r"$1$", r"$2$", r"$4$"])
    axis.set_xlabel(r"Context ratio $L/L^\star(T)$", labelpad=2)
    axis.set_ylabel(r"$\mathrm{Reg}_T/\sqrt{T}$", labelpad=2)
    axis.set_yticks([10, 12, 14, 16, 18, 20, 22])
    axis.grid(True, which="major")

    handles, labels = axis.get_legend_handles_labels()
    legend_order = [0, 2, 1, 3]
    axis.legend(
        [handles[index] for index in legend_order],
        [labels[index] for index in legend_order],
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        bbox_to_anchor=(0.5, 0.985),
        fontsize=6.5,
        borderpad=0.22,
        handlelength=1.45,
        handletextpad=0.3,
        columnspacing=0.8,
        labelspacing=0.25,
        borderaxespad=0.15,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output)
    figure.savefig(args.output.with_suffix(".png"))
    plt.close(figure)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
