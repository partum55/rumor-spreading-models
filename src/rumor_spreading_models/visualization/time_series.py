"""Shares of I, S, R over time: ODE panels and Monte Carlo runs against the ODE."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from rumor_spreading_models.simulation.monte_carlo import MonteCarloResult
from rumor_spreading_models.simulation.ode import OdeResult
from rumor_spreading_models.visualization.style import (
    COLORS,
    MUTED,
    NAMES,
    SHARE_LABEL,
    TAU_LABEL,
    TEXT,
    TIME_LABEL,
    label_line_end,
)


def _tau(res: OdeResult) -> np.ndarray:
    # tau = alpha t for MT and 2 alpha t for DK (mathematical_foundation.md)
    scale = 2.0 if res.params.model == "DK" else 1.0
    return res.t * res.params.alpha * scale


def plot_ode_panels(results: list[OdeResult], *, tau_max: float) -> Figure:
    """One panel per run (usually per rho), I, S, R against dimensionless time."""
    fig, axes = plt.subplots(
        1, len(results), sharey=True, figsize=(4.2 * len(results), 4), squeeze=False
    )
    for ax, res in zip(axes[0], results, strict=True):
        tau = _tau(res)
        shown = tau <= tau_max
        for key, share in (("I", res.i_frac), ("S", res.s_frac), ("R", res.r_frac)):
            ax.plot(tau[shown], share[shown], color=COLORS[key])
        for key, share in (("I", res.i_frac), ("R", res.r_frac)):
            label_line_end(ax, tau[shown][-1], share[shown][-1], key)
        # S ends at 0 next to I for large rho, so label it at its peak instead
        peak = int(np.argmax(res.s_frac))
        ax.annotate(
            "S",
            (tau[peak], res.s_frac[peak]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            color=TEXT,
            fontsize=11,
        )
        ax.set_title(f"ρ = {res.params.rho:g}")
        ax.set_xlabel(TAU_LABEL)
        ax.set_xlim(0, tau_max)
    axes[0][0].set_ylabel(SHARE_LABEL)
    axes[0][0].set_ylim(0, 1.02)
    handles = [plt.Line2D([], [], color=COLORS[k], label=NAMES[k]) for k in COLORS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    return fig


def plot_mc_vs_ode(
    batch: MonteCarloResult, ode: OdeResult, *, n_shown: int = 40
) -> Figure:
    """Spreader share: single Gillespie runs, their mean and the ODE solution."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run in batch.fractions[:n_shown]:
        ax.plot(batch.t, run[1], color=COLORS["S"], alpha=0.15, linewidth=1)
    ax.plot(
        batch.t, batch.mean[1], color=TEXT, linestyle="--", label="середнє запусків"
    )
    ax.plot(ode.t, ode.s_frac, color=COLORS["S"], label="ODE (mean-field)")
    ax.plot([], [], color=COLORS["S"], alpha=0.4, linewidth=1, label="окремі запуски")
    ax.set_xlim(0, batch.t[-1])
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel("частка поширювачів S")
    ax.set_title(
        f"{batch.params.model}, N = {batch.n_people}, k = {batch.k}, "
        f"{batch.fractions.shape[0]} запусків",
        color=MUTED,
        fontsize=11,
    )
    ax.legend()
    return fig
