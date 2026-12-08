"""Shared look of all figures: one fixed color per group (docs.md), recessive axes."""

import matplotlib as mpl
from matplotlib.axes import Axes

# categorical slots 1-3 of the dataviz reference palette; all three pairs pass
# the colorblind checks; contrast on white is < 3:1, so lines get direct labels
COLORS = {"I": "#257de0", "S": "#f47230", "R": "#00b894"}
NAMES = {"I": "I: не чули", "S": "S: поширюють", "R": "R: знають, мовчать"}
TEXT = "#191919"
MUTED = "#666666"
TAU_LABEL = "час τ = αt (безрозмірний)"
TIME_LABEL = "час t (одиниці 1/α)"
SHARE_LABEL = "частка людей"


def apply_style() -> None:
    """Set matplotlib defaults for slide-sized figures."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def label_line_end(ax: Axes, x: float, y: float, text: str) -> None:
    """Direct label right of a line end, in text color; the line carries the hue."""
    ax.annotate(
        text,
        (x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=TEXT,
        fontsize=11,
        annotation_clip=False,
    )
