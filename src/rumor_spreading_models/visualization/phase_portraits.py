import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from rumor_spreading_models.visualization import COLORS


def plot_phase_portrait(
    rho: float,
    i_grid: np.ndarray,  # (n, n) meshgrid of I
    s_grid: np.ndarray,  # (n, n) meshgrid of S
    field: tuple[np.ndarray, np.ndarray],  # (di, ds), NaN outside the triangle
    h: np.ndarray,  # (n, n) first integral H
    trajectories: list[np.ndarray],  # each (2, n_points): I, S
) -> Figure:
    """Triangle D in the (I, S) plane: field, level lines of H, trajectories."""
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    di, ds = field
    norm = np.hypot(di, ds)
    ax.quiver(i_grid, s_grid, di / norm, ds / norm, color="lightgray", pivot="mid")
    ax.contour(i_grid, s_grid, h, levels=14, colors="#999999", linewidths=0.6)
    for path in trajectories:
        ax.plot(path[0], path[1], color=COLORS["S"], lw=1.6)
        ax.plot(path[0, 0], path[1, 0], "o", color=COLORS["S"], ms=4)
    threshold = 1 / (1 + rho)
    ax.axvline(
        threshold, color="black", ls="--", lw=1, label=r"ізокліна $I = 1/(1+\rho)$"
    )
    ax.plot([0, threshold], [0, 0], color=COLORS["R"], lw=4, label="стійкі рівноваги")
    ax.plot([threshold, 1], [0, 0], color=COLORS["I"], lw=4, label="нестійкі рівноваги")
    ax.plot([0, 1], [1, 0], color="black", lw=1)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("$I$ (необізнані)")
    ax.set_ylabel("$S$ (поширювачі)")
    ax.set_title(rf"фазовий портрет, $\rho = {rho:g}$")
    ax.legend(loc="upper right", fontsize=8)
    return fig
