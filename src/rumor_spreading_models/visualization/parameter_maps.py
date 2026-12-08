"""How outcomes depend on rho and N: limits, elasticities, final-size spread."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from rumor_spreading_models.analysis.sensitivity import FinalSizeByN, RhoSweep
from rumor_spreading_models.visualization.style import (
    COLORS,
    MUTED,
    SHARE_LABEL,
    TEXT,
    label_line_end,
)


def plot_rho_sweep(
    sweep: RhoSweep,
    *,
    mc_rho: np.ndarray,
    mc_mean: np.ndarray,
    mc_std: np.ndarray,
) -> Figure:
    """Two panels: R_inf(rho) and S_max(rho) formulas, R_inf with Monte Carlo points."""
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    ax_r.plot(sweep.rho, sweep.r_inf, color=COLORS["R"], label="формула (ODE)")
    ax_r.errorbar(
        mc_rho,
        mc_mean,
        yerr=mc_std,
        fmt="o",
        color=TEXT,
        markersize=6,
        capsize=3,
        label="Gillespie, середнє ± std",
    )
    ax_r.set_ylabel("R∞, частка тих, хто дізнався")
    ax_r.legend(loc="lower right")
    ax_s.plot(sweep.rho, sweep.s_max, color=COLORS["S"])
    ax_s.set_ylabel("S_max, пік поширювачів")
    for ax in (ax_r, ax_s):
        ax.set_xlabel("ρ = β/α (безрозмірний)")
        ax.set_ylim(0, 1.02)
    return fig


def plot_elasticity(sweep: RhoSweep) -> Figure:
    """Elasticity of R_inf and S_max in rho (= in beta, = minus in alpha)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sweep.rho, sweep.r_inf_elasticity, color=COLORS["R"])
    ax.plot(sweep.rho, sweep.s_max_elasticity, color=COLORS["S"])
    label_line_end(ax, sweep.rho[-1], sweep.r_inf_elasticity[-1], "R∞")
    label_line_end(ax, sweep.rho[-1], sweep.s_max_elasticity[-1], "S_max")
    ax.set_xlabel("ρ = β/α (безрозмірний)")
    ax.set_ylabel("% зміни результату на +1% до β")
    ax.set_title("по α те саме зі знаком мінус", color=MUTED, fontsize=11)
    ax.set_ylim(0, None)
    return fig


def plot_final_size_hist(r_inf_runs: np.ndarray, *, limit: float, label: str) -> Figure:
    """Histogram of the final share over runs with the mean-field limit."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(r_inf_runs, bins=30, color=COLORS["R"], edgecolor="white", linewidth=1)
    ax.axvline(limit, color=TEXT, linestyle="--")
    ax.annotate(
        f"mean-field {limit:.3f}",
        (limit, 1),
        xycoords=("data", "axes fraction"),
        xytext=(6, -12),
        textcoords="offset points",
        fontsize=10,
    )
    ax.set_xlabel("R∞, частка тих, хто дізнався")
    ax.set_ylabel("кількість запусків")
    ax.set_title(label, color=MUTED, fontsize=11)
    return fig


def plot_spread_by_n(by_n: FinalSizeByN, *, reference_c: float) -> Figure:
    """Std of the final share against N on log-log axes with a c / sqrt(N) guide."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_line = np.geomspace(by_n.n_people.min(), by_n.n_people.max(), 50)
    ax.plot(n_line, reference_c / np.sqrt(n_line), color=MUTED, linestyle="--")
    label_line_end(ax, n_line[-1], reference_c / np.sqrt(n_line[-1]), "∝ 1/√N")
    ax.plot(by_n.n_people, by_n.std, "o", color=COLORS["R"], markersize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("кількість людей N")
    ax.set_ylabel(f"розкид R∞ (std), {SHARE_LABEL}")
    return fig
