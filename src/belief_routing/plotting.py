"""Shared colors and vector heatmap primitives for the paper figures."""

import numpy as np

# Okabe-Ito's colorblind-safe categorical palette.
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

# Meanings held fixed across figures.
TRANSFORMER_COLOR = OKABE_ITO["blue"]
MAMBA2_COLOR = OKABE_ITO["vermillion"]
BAYES_COLOR = OKABE_ITO["black"]
KERNEL_COLOR = OKABE_ITO["bluish_green"]
KERNEL_SECOND_COLOR = OKABE_ITO["reddish_purple"]

# Achromatic ink is used only for guides and secondary structure.
STRUCTURE_COLOR = "#808080"

# Four Tol-muted colors for the context-length figure.
CONTEXT_HORIZON_COLORS = {512: "#117733", 1024: "#999933", 2048: "#CC6677", 4096: "#AA4499"}
COUNTER_INIT_COLOR = "#555555"


# sRGB / CIE Lab conversion with the D65 white point.
_RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
_D65 = np.array([0.95047, 1.0, 1.08883])


def _hex_to_lab(color):
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92,
                      ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = _RGB_TO_XYZ @ linear / _D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _lab_to_hex(lab):
    lightness, a, b = lab
    fy = (lightness + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * _D65
    linear = np.clip(np.linalg.inv(_RGB_TO_XYZ) @ xyz, 0.0, 1.0)
    rgb = np.where(linear <= 0.0031308, linear * 12.92,
                   1.055 * linear ** (1 / 2.4) - 0.055)
    return "#%02X%02X%02X" % tuple(int(round(255 * v)) for v in rgb)


def lstar_ramp(anchor_hex, name, l_light=100.0, l_dark=40.0, n=256):
    """Paper heatmap ramp: fixed hue and shared, linearly spaced lightness."""
    from matplotlib.colors import LinearSegmentedColormap

    lightness, a, b = _hex_to_lab(anchor_hex)
    colors = []
    for i in range(n):
        level = l_light + (l_dark - l_light) * i / (n - 1)
        chroma = 1.0 if level <= lightness else (l_light - level) / max(l_light - lightness, 1e-9)
        colors.append(_lab_to_hex((level, a * chroma, b * chroma)))
    return LinearSegmentedColormap.from_list(name, colors)


def draw_cells(ax, values, cmap, vmin=0.0, vmax=1.0):
    """Draw vector cells with the paper's 0.5 pt overlap to prevent seams."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    values = np.asarray(values, dtype=float)
    ny, nx = values.shape
    position = ax.get_position()
    width, height = ax.figure.get_size_inches()
    dx = 0.5 / (position.width * width * 72 / nx)
    dy = 0.5 / (position.height * height * 72 / ny)
    norm = Normalize(vmin=vmin, vmax=vmax)
    for i in range(nx - 1, -1, -1):
        for j in range(ny - 1, -1, -1):
            if not np.isfinite(values[j, i]):
                continue
            ax.add_patch(Rectangle(
                (i - 0.5 - dx, j - 0.5 - dy), 1 + dx, 1 + dy,
                facecolor=cmap(norm(values[j, i])), edgecolor="none", linewidth=0,
            ))
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    image = ScalarMappable(norm=norm, cmap=cmap)
    image.set_array(values)
    return image


def render_case2a(panels, output, *, titles=("Transformer", "Mamba-2"), boundary=17,
                  latex_titles=False):
    """Render the paper's fixed four-panel Case 2.a layout.

    Panels are dictionaries in attention D1, attention D2, SSM D1, SSM D2
    order. Each supplies ``x``, ``y``, ``values``, ``x_ticks``, and ``y_ticks``
    (None hides that axis), plus optional ``label``, ``label_color`` and ``tick_offsets``
    (x-tick label to horizontal points). Coordinates are categorical cell
    centers; the guide is the left edge of ``boundary``.
    NaNs remain gray, and the common color range is [0, 1].
    ``latex_titles`` uses LaTeX only for the two family headings,
    preserving the compact Times/STIX labels elsewhere in the figure.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib.transforms import ScaledTranslation

    if len(panels) != 4:
        raise ValueError("Case 2.a requires attention and SSM panels at both depths")
    for panel in panels:
        if np.asarray(panel["values"]).shape != (len(panel["y"]), len(panel["x"])):
            raise ValueError("Panel values must match its y and x coordinates")

    # Paper figure dimensions (points).
    width, height = 221.5, 97.6
    group_width, group_height = 82.75, 59.60
    heat_width = 61.75
    bottom, left, group_gap = 24.0, 26.0, 27.0
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "standard",
    })
    fig = plt.figure(figsize=(width / 72, height / 72))

    def axes(x, y, axis_width, axis_height):
        return fig.add_axes([x / width, y / height, axis_width / width, axis_height / height])

    def heatmap(ax, panel, cmap, *, depth, xlabel="", guide=False):
        x, y = list(panel["x"]), list(panel["y"])
        ax.set_facecolor("#D9D9D9")
        image = draw_cells(ax, panel["values"], cmap)
        visible_x, visible_y = panel["x_ticks"], panel["y_ticks"]
        ax.set_xticks(range(len(x)), [str(v) if v in (visible_x or []) else "" for v in x])
        if visible_y is None:
            ax.set_yticks([])
        else:
            ax.set_yticks(range(len(y)), [str(v) if v in visible_y else "" for v in y])
            ax.set_ylabel(r"$Hd$", labelpad=-1.0)
        ax.set_xlabel(xlabel, labelpad=1.0)
        ax.tick_params(length=2, pad=1.4)
        ax.grid(False)
        if guide and boundary is not None and boundary in x:
            ax.axvline(x.index(boundary) - 0.5, color="0.15", linestyle="--",
                       linewidth=0.9, zorder=3)
        height_pt = ax.get_position().height * height
        ax.text(0.5, 1 - 3.0 / height_pt, panel.get("label", rf"$D\!=\!{depth}$"),
                transform=ax.transAxes, fontsize=6.5, color=panel.get("label_color", "black"),
                ha="center", va="top", zorder=5)
        return image

    def shift_tick(ax, label, points):
        for text in ax.get_xticklabels():
            if text.get_text() == str(label):
                text.set_transform(text.get_transform()
                                   + ScaledTranslation(points / 72, 0, fig.dpi_scale_trans))

    sub_height = (group_height - 5.0) / 2
    ssm_x = left + group_width + group_gap
    ssm_gap = heat_width * (0.028 / 0.308)
    ssm_width = (heat_width - ssm_gap) / 2
    ax_t1 = axes(left, bottom + sub_height + 5.0, heat_width, sub_height)
    ax_t2 = axes(left, bottom, heat_width, sub_height)
    ax_s1 = axes(ssm_x, bottom, ssm_width, group_height)
    ax_s2 = axes(ssm_x + ssm_width + ssm_gap, bottom, ssm_width, group_height)
    blue = lstar_ramp(TRANSFORMER_COLOR, "transformer")
    orange = lstar_ramp(MAMBA2_COLOR, "mamba2")

    image_t = heatmap(ax_t1, panels[0], blue, depth=1)
    heatmap(ax_t2, panels[1], blue, depth=2, xlabel=r"$L$", guide=True)
    image_s = heatmap(ax_s1, panels[2], orange, depth=1,
                      xlabel=r"$d_{\mathrm{conv}}$", guide=True)
    heatmap(ax_s2, panels[3], orange, depth=2,
            xlabel=r"$d_{\mathrm{conv}}$", guide=True)

    # Label nudges are data-specific; tick marks stay at the cell centers.
    for ax, panel in zip((ax_t1, ax_t2, ax_s1, ax_s2), panels):
        for label, points in panel.get("tick_offsets", {}).items():
            shift_tick(ax, label, points)
    for ax in (ax_s1, ax_s2):
        ax.xaxis.labelpad -= 0.72  # Align the d_conv and L text baselines.

    for image, x in ((image_t, left), (image_s, ssm_x)):
        cax = axes(x + heat_width + 3.6, bottom, 4.4, group_height)
        bar = fig.colorbar(image, cax=cax, ticks=[0, 0.5, 0.8, 1])
        bar.ax.tick_params(length=2, pad=1.4, labelsize=6)
        bar.outline.set_linewidth(0.6)
        bar.ax.set_yticklabels(["0", "0.5", "0.8", "1"])

    title_y = (bottom + group_height + 3.0) / height
    title_labels = []
    for x, letter, title in ((left, "(a)", titles[0]), (ssm_x, "(b)", titles[1])):
        fig.text((x - 20) / width, title_y, letter, fontsize=8, va="bottom", ha="left")
        title_labels.append(fig.text((x + heat_width / 2) / width, title_y, title,
                                     fontsize=8, va="bottom", ha="center"))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        if latex_titles:
            from matplotlib.font_manager import FontProperties
            from matplotlib.text import Text

            # TeX reads global font settings; pin existing labels before
            # selecting LaTeX math for the headings.
            fig.canvas.draw()
            body_font = FontProperties(family="serif").get_name()
            for label in fig.findobj(match=Text):
                label.set_fontfamily(body_font)
            for label in title_labels:
                label.set_fontfamily("serif")
                label.set_usetex(True)
            plt.rcParams.update({
                "font.serif": ["Computer Modern Roman"],
                "text.latex.preamble": r"\usepackage{amsmath}\usepackage{times}",
            })
        fig.savefig(output)
        if output.suffix.lower() == ".pdf":
            fig.savefig(output.with_suffix(".png"))
    plt.close(fig)
