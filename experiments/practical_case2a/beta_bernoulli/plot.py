"""Plot Case 2.a Beta–Bernoulli-bandit test scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from belief_routing.plotting import render_case2a


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def displayed_panel(panel, *, x_ticks=(),
                    y_ticks=None, label_color="black", tick_offsets=None):
    """Format the score matrix and its tick labels."""
    x, y = panel["x"], panel["y"]
    values = np.asarray(panel["scores"], dtype=float)
    if values.shape != (len(y), len(x)) or not np.isfinite(values).all():
        raise ValueError("Panel must contain a finite score for every coordinate")
    return {"x": x, "y": y, "values": values, "x_ticks": x_ticks,
            "y_ticks": y_ticks, "label_color": label_color,
            "tick_offsets": {} if tick_offsets is None else tick_offsets}


def render(data_path: Path, output: Path):
    data = json.loads(data_path.read_text())
    if "panels" not in data.get("mamba2", {}) or "D2" not in data["mamba2"]["panels"]:
        raise ValueError("The four-panel figure needs both Mamba depths; use data/paper_heatmap.json")
    tf = data["transformer"]["panels"]
    mamba = data["mamba2"]["panels"]
    panels = [
        displayed_panel(tf["D1"], y_ticks=tf["D1"]["y"]),
        displayed_panel(tf["D2"], x_ticks=tf["D2"]["x"], y_ticks=tf["D2"]["y"],
                        tick_offsets={tf["D2"]["x"][-1]: 1.8}),
        displayed_panel(mamba["D1"],
                        x_ticks=[16, 17, 40], y_ticks=mamba["D1"]["y"],
                        label_color="white", tick_offsets={16: -2.2}),
        displayed_panel(mamba["D2"],
                        x_ticks=[16, 17, 40], label_color="white", tick_offsets={16: -2.2}),
    ]
    render_case2a(panels, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "paper_heatmap.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "positional_routing_beta_bernoulli.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
