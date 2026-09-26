"""Reproduce the paper's content-routing resource-scaling figure."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetBox
from matplotlib.transforms import Bbox, ScaledTranslation

from belief_routing.plotting import MAMBA2_COLOR, TRANSFORMER_COLOR


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


class SharedLegendRow(OffsetBox):
    """Keep matching row heights for the plain-text and math legends."""

    def __init__(self, item, row):
        super().__init__()
        self._children = [item]
        self.row = row

    def _get_bbox_and_child_offsets(self, renderer):
        own = self._children[0].get_bbox(renderer)
        boxes = [item.get_bbox(renderer) for item in self.row]
        bounds = Bbox.from_extents(own.x0, min(b.y0 for b in boxes),
                                  own.x1, max(b.y1 for b in boxes))
        return bounds, [(0, 0)]


def render(data_path: Path, output: Path) -> None:
    data = json.loads(data_path.read_text())["resource_scaling"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "standard",
    })
    width, height = 119.75, 88.6
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([34 / width, 24 / height, 82.75 / width, 59.6 / height])

    R = data["R"]
    # Both reference curves are anchored at the first measured point.
    references = []
    for values, color, label in [
        ("log_reference", TRANSFORMER_COLOR, r"$\!\!\propto\log R$"),
        ("linear_reference", MAMBA2_COLOR, r"$\!\!\propto R$"),
    ]:
        references.append(ax.plot(R, data[values], "--", color=color, lw=0.6,
                                  alpha=0.55, zorder=1, label=label)[0])
    measured = [
        ax.plot(R, data["transformer_Hd"], "o-", color=TRANSFORMER_COLOR,
                ms=2.4, lw=1.0, zorder=3, label="Transformer")[0],
        ax.plot(R, data["mamba2_Hd"], "s-", color=MAMBA2_COLOR,
                ms=2.4, lw=1.0, zorder=3, label="Mamba-2")[0],
    ]
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(R, [str(v) for v in R])
    ticks = [16, 64, 256, 1024, 4096, 16384]
    ax.set_yticks(ticks, [str(v) for v in ticks])
    ax.set_ylim(6, 32768)
    ax.set_xlim(7, 180)
    ax.set_xlabel(r"$R$", labelpad=1.0)
    ax.set_ylabel(r"smallest $Hd$", labelpad=1.0)
    ax.tick_params(length=2.0, pad=1.4)
    ax.grid(alpha=0.22, lw=0.4)
    legends = []
    for handles, location, anchor, content_shift in [
        (measured, "upper left", (4 / 82.75, 1 - 1 / 59.6), -0.15),
        (references, "center", (0.83, 0.362), -0.4),
    ]:
        legend = ax.legend(handles=handles, ncol=1, loc=location,
                           bbox_to_anchor=anchor, fontsize=5.5, frameon=True,
                           framealpha=0.92, borderaxespad=0, handlelength=0.9,
                           handletextpad=0.25, borderpad=0.30, labelspacing=0.15)
        legend.get_frame().set_linewidth(0.6)
        legend.get_frame().set_edgecolor("0.85")
        shift = ScaledTranslation(0, content_shift / 72, fig.dpi_scale_trans)
        for artist in [*legend.get_texts(), *legend.legend_handles]:
            artist.set_transform(artist.get_transform() + shift)
        ax.add_artist(legend)
        legends.append(legend)

    # Match actual row geometry across both boxes, not just numeric padding.
    columns = [legend._legend_handle_box.get_children()[0] for legend in legends]
    rows = list(zip(*(column.get_children() for column in columns)))
    for index, column in enumerate(columns):
        column._children = [SharedLegendRow(row[index], row) for row in rows]
    for legend in legends:
        legend._legend_box.set_figure(fig)
        legend._legend_box.axes = ax

    # Hollow square marks the largest tested width, not a successful frontier.
    if data["mamba2_Hd"][-1] is None:
        ax.plot([128], [16384], marker="s", linestyle="none", markersize=2.4,
                markerfacecolor="white", markeredgecolor=MAMBA2_COLOR,
                markeredgewidth=.8, zorder=4)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    if output.suffix.lower() == ".pdf":
        fig.savefig(output.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "plot_data.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "resource_scaling.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
