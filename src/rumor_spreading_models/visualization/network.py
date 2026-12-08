"""Final rumor size on different contact graphs against the mean-field limit."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from rumor_spreading_models.visualization.style import COLORS, MUTED, TEXT


def plot_network_final_sizes(
    names: list[str], r_inf_runs: list[np.ndarray], *, limit: float
) -> Figure:
    """One column of dots per graph (every run is a dot) plus its mean.

    Dots near zero are runs where the rumor died early, which happens on
    graphs but practically never with homogeneous mixing.
    """
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for x, runs in enumerate(r_inf_runs):
        # evenly spread offsets instead of random jitter, so the figure is reproducible
        offsets = np.linspace(-0.25, 0.25, runs.size)
        ax.plot(x + offsets, np.sort(runs), "o", color=COLORS["R"], alpha=0.5, ms=5)
        ax.plot([x - 0.32, x + 0.32], [runs.mean()] * 2, color=TEXT, linewidth=2.5)
    ax.axhline(limit, color=MUTED, linestyle="--", linewidth=1.5)
    ax.annotate(
        f"mean-field {limit:.3f}",
        (len(names) - 0.5, limit),
        xytext=(0, 6),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=10,
    )
    ax.plot([], [], "o", color=COLORS["R"], alpha=0.5, label="один запуск")
    ax.plot([], [], color=TEXT, linewidth=2.5, label="середнє")
    ax.legend(loc="lower right")
    ax.set_xticks(range(len(names)), names)
    ax.set_xlabel("хто з ким спілкується (тип мережі)")
    ax.set_ylabel("R∞, частка тих, хто дізнався")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="x", visible=False)
    return fig
