"""Reproduce the appendix's analytical Case 2.a heatmaps."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from belief_routing.plotting import render_case2a


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def render(data_path: Path, output: Path) -> None:
    data = json.loads(data_path.read_text())
    panels = []
    for grid in data["grids"]:
        attention = grid["model"] == "attention"
        depth, widths, reaches = grid["depth"], grid["Hd"], grid["reach"]
        panels.append({
            "x": reaches, "y": widths, "values": grid["values"],
            "x_ticks": ([] if depth == 1 else [v for v in reaches if v not in (16, 64)])
                       if attention else reaches,
            "y_ticks": widths[::2] if attention else (widths if depth == 1 else None),
            "label_color": "black" if attention and depth == 1 else "white",
        })
    render_case2a(
        panels, output,
        titles=(r"$\mathcal{F}_{\mathrm{att}}(D,d,1,L)$",
                r"$\mathcal{F}_{\mathrm{SSM}}(D,d,1,d_{\mathrm{conv}})$"),
        boundary=data["world"]["route_lag"] + 1,
        latex_titles=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/plot_data.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/analytical_case2a_k4.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
