"""Shared figure style, so every chart in the notebooks and the report looks the same.

Colors come from a palette checked for color-vision deficiency (colorblind safety)
on a white page:
  - BLUE   = "Not canceled", and the default color for any single-series chart
  - ORANGE = "Canceled"
  - AQUA   = third series (only used with direct labels, since it is light on white)
  - MODEL_COLORS = one fixed color per algorithm, used in every model-comparison chart
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"     # light on white: only used with direct labels

# Each algorithm keeps one color in every figure (palette order, checked for colorblind safety)
MODEL_ORDER = ["Naive Bayes", "Decision Tree", "Logistic Regression", "Random Forest"]
MODEL_COLORS = dict(zip(MODEL_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))

INK = "#0b0b0b"        # titles
INK_2 = "#52514e"      # labels, annotations
MUTED = "#898781"      # tick labels, reference lines
GRID = "#e1e0d9"       # hairline gridlines
AXIS = "#c3c2b7"       # baseline / axis lines

CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_LABELS = {0: "Not canceled", 1: "Canceled"}


def apply_style() -> None:
    """Set matplotlib defaults: thin marks, light solid gridlines, no top/right frame."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA]),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2,
    })


def label_line_ends(ax, items, gap_pt: float = 12, x_offset: float = 0.9) -> None:
    """Name each line at its right end instead of using a legend.

    items: list of (x_end, y_end, text, color). Labels that would overlap are pushed apart
    (at least gap_pt points), and a thin leader line in the line's color connects each label
    to its line. Call it after the axis limits are final.
    """
    ax.set_ylim(ax.get_ylim())                                     # freeze the axis range
    y0, y1 = ax.get_ylim()
    height_pt = ax.get_window_extent().height * 72 / ax.figure.dpi
    gap = gap_pt * (y1 - y0) / height_pt                            # points -> data units
    items = sorted(items, key=lambda t: t[1])
    pos = [t[1] for t in items]
    for _ in range(500):
        moved = False
        for i in range(len(pos) - 1):
            overlap = gap - (pos[i + 1] - pos[i])
            if overlap > 1e-12:
                pos[i] -= overlap / 2
                pos[i + 1] += overlap / 2
                moved = True
        if not moved:
            break
    for (x, yv, text, color), ly in zip(items, pos):
        ax.plot([x + 0.22 * x_offset, x + x_offset], [yv, ly], color=color, linewidth=0.9, solid_capstyle="round")
        ax.text(x + 1.15 * x_offset, ly, text, va="center", fontsize=9, color=INK_2)


def save_fig(fig, name: str, folder: Path) -> Path:
    """Save a figure as PNG into the figures folder and return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path
