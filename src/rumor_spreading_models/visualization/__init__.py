from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# one fixed color per group in every figure, .claude/rules/docs.md
COLORS = {"I": "#4C78A8", "S": "#E45756", "R": "#54A24B"}
LABELS = {
    "I": "необізнані $I$",
    "S": "поширювачі $S$",
    "R": "стримувачі $R$",
}


def save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
