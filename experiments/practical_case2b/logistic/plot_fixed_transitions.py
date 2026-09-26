"""Plot the Mamba-2 transition-selectivity comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from belief_routing.plotting import MAMBA2_COLOR, draw_cells, lstar_ramp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def render(data_path, output):
    panel = json.loads(data_path.read_text())["mechanisms"]["mamba2"]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "savefig.bbox": "standard",
    })
    # Fig. 5(b) dimensions in points, extended by one panel and one gap.
    heat_width = 61.75
    gap = heat_width * (0.028 / 0.308)
    panel_width = (heat_width - gap) / 2
    width = (221.5 - 82.75 - 27.0) + panel_width + gap
    height = 97.6
    left, bottom, panel_height = 26, 24, 59.6
    fig = plt.figure(figsize=(width / 72, height / 72))
    for index, (name, label, ink) in enumerate([
        ("ablated", "Ablated", "black"),
        ("fixed_transitions", "Fixed\ntransitions", "white"),
        ("full", "Full", "white"),
    ]):
        values = np.asarray(panel["series"][name], dtype=float)
        if values.shape != (len(panel["y"]), len(panel["x"])) or not np.isfinite(values).all():
            raise ValueError("Every heatmap cell must have a finite test score")
        ax = fig.add_axes([(left + index * (panel_width + gap)) / width,
                           bottom / height, panel_width / width, panel_height / height])
        image = draw_cells(ax, values, lstar_ramp(MAMBA2_COLOR, "mamba2"))
        ax.set_xticks(range(len(panel["x"])), [str(v) for v in panel["x"]])
        ax.set_yticks(range(len(panel["y"])), [str(v) for v in panel["y"]] if index == 0 else [])
        ax.set_xlabel(r"$d_{\mathrm{conv}}$", labelpad=.28)
        if index == 0:
            ax.set_ylabel(r"$Hd$", labelpad=-1)
        ax.tick_params(length=2, pad=1.4)
        ax.grid(False)
        ax.text(.5, 1 - 3 / panel_height, label, transform=ax.transAxes,
                ha="center", va="top", fontsize=6.5, color=ink, zorder=5)
    right = left + 3 * panel_width + 2 * gap
    cax = fig.add_axes([(right + 3.6) / width, bottom / height, 4.4 / width, panel_height / height])
    bar = fig.colorbar(image, cax=cax, ticks=[0, .5, .8, 1])
    bar.ax.set_yticklabels(["0", "0.5", "0.8", "1"])
    bar.ax.tick_params(length=2, pad=1.4, labelsize=6)
    bar.outline.set_linewidth(.6)
    fig.text((left + right) / 2 / width, (bottom + panel_height + 3) / height,
             r"Mamba-2 ($D=2$)", ha="center", va="bottom", fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    if output.suffix.lower() == ".pdf":
        fig.savefig(output.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/plot_data.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/content_routing_fixed_transitions.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
