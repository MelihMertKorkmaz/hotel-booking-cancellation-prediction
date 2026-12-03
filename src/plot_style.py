"""Shared figure style, so every chart in the notebooks and the report looks the same.

The project's own palette: deep teal, brick, violet-plum and ochre. It was designed in
OKLCH and checked with a palette validator on a white page: every color sits in the
readable lightness band with enough chroma, reaches 3:1 contrast against white, and every
pair (not just neighbors) stays distinguishable under protanopia and deuteranopia.
  - TEAL  = "Not canceled", and the default color for any single-series chart
  - BRICK = "Canceled"
  - PLUM, OCHRE = third and fourth series
  - MODEL_COLORS = one fixed color per algorithm, used in every model-comparison chart
  - SEQ_CMAP ("hotel_teal") = one-hue teal ramp, light to dark, for heatmaps such as
    confusion matrices; TEAL_LIGHT / TEAL_DARK are its light and dark steps
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

TEAL = "#169a92"       # OKLCH L 0.62, C 0.104, h 188
BRICK = "#c04637"      # OKLCH L 0.56, C 0.16,  h 30
PLUM = "#614092"       # OKLCH L 0.45, C 0.13,  h 300
OCHRE = "#be8b0f"      # OKLCH L 0.67, C 0.135, h 82

# One-hue teal ramp (OKLCH h 190, L 0.97 -> 0.42, chroma rising with depth), light to dark
TEAL_RAMP = ["#ebf8f7", "#c5e6e3", "#98d1cc", "#5ab7b1", "#279993", "#1a7873", "#125855"]
TEAL_LIGHT, TEAL_DARK = TEAL_RAMP[2], TEAL_RAMP[-1]
SEQ_CMAP = LinearSegmentedColormap.from_list("hotel_teal", TEAL_RAMP)
mpl.colormaps.register(SEQ_CMAP, force=True)          # usable as cmap="hotel_teal"

# Each algorithm keeps one color in every figure. The two finalists (Random Forest and
# Logistic Regression) get the two strongest, most different hues.
MODEL_ORDER = ["Naive Bayes", "Decision Tree", "Logistic Regression", "Random Forest"]
MODEL_COLORS = dict(zip(MODEL_ORDER, [OCHRE, PLUM, TEAL, BRICK]))

INK = "#0b0b0b"        # titles
INK_2 = "#52514e"      # labels, annotations
MUTED = "#898781"      # tick labels, reference lines
GRID = "#e1e0d9"       # hairline gridlines
AXIS = "#c3c2b7"       # baseline / axis lines

CLASS_COLORS = {0: TEAL, 1: BRICK}
CLASS_LABELS = {0: "Not canceled", 1: "Canceled"}


def text_on(fill) -> str:
    """White or dark ink, whichever has the higher WCAG contrast against the fill color."""
    def lum(rgb):
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    f = lum(mpl.colors.to_rgb(fill))
    ratio = lambda a, b: (max(a, b) + 0.05) / (min(a, b) + 0.05)
    return "white" if ratio(1.0, f) >= ratio(lum(mpl.colors.to_rgb(INK)), f) else INK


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
        "axes.prop_cycle": cycler(color=[TEAL, BRICK, PLUM, OCHRE]),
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
