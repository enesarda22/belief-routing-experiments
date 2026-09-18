"""Plot the paper's Case 2.b mechanism heatmaps from the saved matrices."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

from tpomdp.plotting import MAMBA2_COLOR, TRANSFORMER_COLOR, draw_cells, lstar_ramp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TF_ROWS = [8, 10, 12, 16]
TF_COLUMNS = [16, 24, 32, 40, 63, 64, 256]


def render(data_path, output):
    data = json.loads(data_path.read_text())["mechanisms"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "standard",
    })

    # Paper dimensions in points; cells use equally spaced categorical axes.
    width, height = 221.5, 97.6
    left, bottom, group_gap = 26.0, 24.0, 27.0
    group_width, group_height, heat_width = 82.75, 59.6, 61.75
    mamba_gap = heat_width * (0.028 / 0.308)
    mamba_width = (heat_width - mamba_gap) / 2
    transformer_height = (group_height - 5.0) / 2
    fig = plt.figure(figsize=(width / 72, height / 72))

    def axes(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    families = [
        ("transformer", r"Transformer ($D=2$)", "(a)", left, TRANSFORMER_COLOR,
         [("linear", "No softmax", "black"), ("softmax", "Softmax", "white")]),
        ("mamba2", r"Mamba-2 ($D=2$)", "(b)", left + group_width + group_gap, MAMBA2_COLOR,
         [("T0W0R1", "Ablated", "black"), ("T1W1R1", "Full", "white")]),
    ]
    for family, title, letter, x0, color, series in families:
        panel = data[family]
        cmap = lstar_ramp(color, family)
        for i, (name, label, ink) in enumerate(series):
            stacked = family == "transformer"
            panel_height = transformer_height if stacked else group_height
            ax = axes(x0 if stacked else x0 + i * (mamba_width + mamba_gap),
                      bottom + (transformer_height + 5) * (1 - i) if stacked else bottom,
                      heat_width if stacked else mamba_width, panel_height)
            values = np.asarray(panel["series"][name], dtype=float)
            if values.shape != (len(panel["y"]), len(panel["x"])) or not np.isfinite(values).all():
                raise ValueError(f"{family}/{name}: every cell must have a finite score")
            rows = TF_ROWS if stacked else panel["y"]
            columns = TF_COLUMNS if stacked else panel["x"]
            values = values[np.ix_([panel["y"].index(row) for row in rows],
                                  [panel["x"].index(column) for column in columns])]
            image = draw_cells(ax, values, cmap)
            ax.set_xticks(range(len(columns)), [str(v) for v in columns])
            ax.set_yticks(range(len(rows)), [str(v) for v in rows])
            ax.set_xlabel(r"$L$" if stacked and i else
                          ("" if stacked else r"$d_{\mathrm{conv}}$"), labelpad=1)
            if stacked or i == 0:
                ax.set_ylabel(r"$Hd$", labelpad=-1)
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=2, pad=1.4)
            ax.grid(False)
            if stacked and i == 0:
                ax.set_xticklabels([])
            if stacked and i == 1:
                for tick in ax.get_xticklabels():
                    if tick.get_text() == "256":
                        tick.set_transform(tick.get_transform()
                                           + ScaledTranslation(2 / 72, 0, fig.dpi_scale_trans))
            if not stacked:
                ax.xaxis.labelpad -= 0.72  # Align the d_conv and L baselines.
            ax.text(0.5, 1 - 3 / panel_height, label, transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.5, color=ink, zorder=5)

        cax = axes(x0 + heat_width + 3.6, bottom, 4.4, group_height)
        bar = fig.colorbar(image, cax=cax, ticks=[0, 0.5, 0.8, 1])
        bar.ax.set_yticklabels(["0", "0.5", "0.8", "1"])
        bar.ax.tick_params(length=2, pad=1.4, labelsize=6)
        bar.outline.set_linewidth(0.6)
        title_y = (bottom + group_height + 3) / height
        fig.text((x0 - 20) / width, title_y, letter, fontsize=8, va="bottom", ha="left")
        fig.text((x0 + heat_width / 2) / width, title_y, title,
                 fontsize=8, va="bottom", ha="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "plot_data.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "content_routing.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
