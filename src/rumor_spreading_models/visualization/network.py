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


# one marker per graph instead of extra hues: the I/S/R colors keep their meaning
MARKERS = ("o", "s", "^", "D")


def plot_network_rho_sweep(
    rho: np.ndarray,
    mean_field: np.ndarray,
    mc_rho: np.ndarray,
    graph_means: dict[str, np.ndarray],
) -> Figure:
    """Mean final share against rho on several graphs and the mean-field curve."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    # curves meet near 1 at large rho, so a legend instead of end labels
    ax.plot(rho, mean_field, color=COLORS["R"], linewidth=2.5, label="mean-field")
    for marker, (name, means) in zip(MARKERS, graph_means.items(), strict=False):
        ax.plot(
            mc_rho, means, marker=marker, color=TEXT, linewidth=1.2, ms=7, label=name
        )
    ax.legend(loc="lower right")
    ax.set_xlabel("ρ = β/α (безрозмірний)")
    ax.set_ylabel("R∞, частка тих, хто дізнався")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, rho[-1])
    return fig
