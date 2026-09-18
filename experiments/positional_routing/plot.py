"""Reproduce the paper's Case 2.a heatmap from precomputed scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from tpomdp.plotting import render_case2a


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# Displayed subsets of the installed paper figure.
TF_ROWS_D2 = [4, 8, 32, 128, 512]
TF_COLUMNS = [16, 17, 32, 64, 128, 256]
MAMBA_COLUMNS = [16, 17, 24, 32, 40]


def displayed_panel(panel, *, rows=None, columns=None, x_ticks=(),
                    y_ticks=None, label_color="black", tick_offsets=None):
    """Select the paper's displayed coordinates without changing any scores."""
    x, y = panel["x"], panel["y"]
    values = np.asarray(panel[panel.get("display", "selection")], dtype=float)
    if values.shape != (len(y), len(x)) or not np.isfinite(values).all():
        raise ValueError("Panel must contain a finite score for every coordinate")
    rows = y if rows is None else rows
    columns = x if columns is None else columns
    values = values[np.ix_([y.index(v) for v in rows], [x.index(v) for v in columns])]
    return {"x": columns, "y": rows, "values": values, "x_ticks": x_ticks,
            "y_ticks": y_ticks, "label_color": label_color,
            "tick_offsets": {} if tick_offsets is None else tick_offsets}


def render(data_path: Path, output: Path):
    data = json.loads(data_path.read_text())
    if "panels" not in data.get("mamba2", {}) or "D2" not in data["mamba2"]["panels"]:
        raise ValueError("The four-panel figure needs both Mamba depths; use data/paper_heatmap.json")
    tf = data["transformer"]["panels"]
    mamba = data["mamba2"]["panels"]
    panels = [
        displayed_panel(tf["D1"], columns=TF_COLUMNS, y_ticks=tf["D1"]["y"]),
        displayed_panel(tf["D2"], rows=TF_ROWS_D2, columns=TF_COLUMNS,
                        x_ticks=TF_COLUMNS, y_ticks=TF_ROWS_D2,
                        tick_offsets={TF_COLUMNS[-1]: 1.8}),
        displayed_panel(mamba["D1"], columns=MAMBA_COLUMNS,
                        x_ticks=[16, 17, 40], y_ticks=mamba["D1"]["y"],
                        label_color="white", tick_offsets={16: -2.2}),
        displayed_panel(mamba["D2"], columns=MAMBA_COLUMNS,
                        x_ticks=[16, 17, 40], label_color="white", tick_offsets={16: -2.2}),
    ]
    render_case2a(panels, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "paper_heatmap.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "positional_routing.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
