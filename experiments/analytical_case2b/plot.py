"""Plot analytical Case 2.b with the paper's shared Case 2.a heatmap design."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from belief_routing.plotting import render_case2a

HERE = Path(__file__).resolve().parent


def render(data_path: Path, output: Path) -> None:
    data = json.loads(data_path.read_text())
    if (data["cell_count"], data["total_attempts"]) != (72, 1440):
        raise ValueError("This figure requires the completed 72-cell paper grid")
    panels, measured_cells = [], 0
    for index, (name, label, ink) in enumerate((
        ("attention_linear", "No softmax", "black"),
        ("attention_softmax", "Softmax", "white"),
        ("ssm_fixed", "Fixed", "white"),
        ("ssm_selective", "Selective", "white"),
    )):
        source = data["panels"][name]
        rows, columns = source["rows"], source["columns"]
        values = np.asarray(source["max_score"], dtype=float)
        if values.shape != (len(rows), len(columns)) or not np.isfinite(values).all():
            raise ValueError(f"Missing or malformed measured cells: {name}")
        measured_cells += values.size
        expected_rows = [2, 4, 8, 16] if index < 2 else [1, 2, 4, 8, 16]
        if rows != expected_rows:
            raise ValueError(f"Rows do not match the paper grid: {name}")
        panels.append(dict(
            x=columns, y=rows, values=values,
            x_ticks=[] if index == 0 else columns,
            y_ticks=None if index == 3 else rows,
            label=label, label_color=ink,
        ))
    if measured_cells != data["cell_count"]:
        raise ValueError("Panel sizes do not match the complete measured grid")
    # Case 2.b has no positional K boundary; retain all other design settings.
    render_case2a(
        panels, output,
        titles=(r"$\mathcal{F}_{\mathrm{att}}^{\mathrm{sm}}(2,d,2,L)$",
                r"$\mathcal{F}_{\mathrm{SSM}}^{\mathrm{sel}}(2,d,1,d_{\mathrm{conv}})$"),
        boundary=None,
        latex_titles=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "plot_data.json")
    parser.add_argument("--output", type=Path,
                        default=HERE.parents[1] / "figures" / "analytical_case2b.pdf")
    args = parser.parse_args()
    render(args.data, args.output)
    print(f"Wrote {args.output} and {args.output.with_suffix('.png')}")
