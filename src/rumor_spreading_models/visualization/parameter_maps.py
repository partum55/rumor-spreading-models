import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rumor_spreading_models.visualization import COLORS


def plot_rho_dependence(curve: pd.DataFrame, mc: pd.DataFrame) -> Figure:
    """curve: rho, r_inf, s_max (formulas). mc: rho, r_mean, r_sd, s_mean, s_sd."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = (
        (axes[0], "r_inf", "r", r"$R_\infty$", 2.0),
        (axes[1], "s_max", "s", r"$S_{\max}$", 0.5),
    )
    for ax, column, key, label, slope in panels:
        ax.plot(curve["rho"], curve[column], color="black", label="формула")
        ax.errorbar(
            mc["rho"],
            mc[f"{key}_mean"],
            yerr=mc[f"{key}_sd"],
            fmt="o",
            capsize=3,
            color=COLORS["S"],
            label="Монте-Карло",
        )
        small = curve["rho"] <= 0.5
        ax.plot(
            curve.loc[small, "rho"],
            slope * curve.loc[small, "rho"],
            ls="--",
            color="gray",
            label=rf"асимптотика ${slope:g}\rho$",
        )
        ax.set_xscale("log")
        ax.set_xlabel(r"$\rho = \beta/\alpha$")
        ax.set_ylabel(label)
        ax.legend()
    return fig


def plot_forgetting(
    ext: pd.DataFrame, hist: np.ndarray, grid: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Figure:
    """ext: delta_over_beta, p_ext, se. hist: final sizes. grid: (rho, d, R_inf)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ax = axes[0]
    ax.errorbar(
        ext["delta_over_beta"],
        ext["p_ext"],
        yerr=2 * ext["se"],
        fmt="o",
        capsize=3,
        color=COLORS["S"],
        label="Монте-Карло ($\\pm 2$ SE)",
    )
    ax.plot([0, 1], [0, 1], color="black", label=r"теорія $\delta/\beta$")
    ax.set_xlabel(r"$\delta/\beta$")
    ax.set_ylabel("ймовірність згасання")
    ax.legend()
    axes[1].hist(hist, bins=40, color=COLORS["R"], alpha=0.8)
    axes[1].set_xlabel("частка тих, хто дізнався чутку")
    axes[1].set_ylabel("кількість запусків")
    axes[1].set_title("два піки при $\\delta > 0$")
    rho, d, size = grid
    mesh = axes[2].pcolormesh(rho, d, size, shading="auto", vmin=0, vmax=1)
    axes[2].plot(
        [rho.min(), rho.max()],
        [rho.min(), rho.max()],
        color="white",
        ls="--",
        label=r"поріг $\delta/\alpha = \rho$",
    )
    axes[2].set_xlabel(r"$\rho = \beta/\alpha$")
    axes[2].set_ylabel(r"$\delta/\alpha$")
    axes[2].set_ylim(d.min(), d.max())
    axes[2].legend(loc="upper left")
    fig.colorbar(mesh, ax=axes[2], label=r"$R_\infty$")
    return fig


def plot_prebunk(curve: pd.DataFrame, mc: pd.DataFrame) -> Figure:
    """curve: rho, p, heard, threshold. mc: rho, p, mean, sd."""
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for color, (rho, part) in zip(
        ("#4C78A8", "#F58518", "#B279A2"), curve.groupby("rho"), strict=False
    ):
        ax.plot(part["p"], part["heard"], color=color, label=rf"$\rho = {rho:g}$")
        ax.axvline(part["threshold"].iloc[0], color=color, ls=":", lw=1)
        dots = mc[mc["rho"] == rho]
        ax.errorbar(
            dots["p"], dots["mean"], yerr=dots["sd"], fmt="o", color=color, ms=4
        )
    ax.set_xlabel(r"частка стримувачів на старті $p$ (prebunking)")
    ax.set_ylabel("частка, що дізналась чутку під час спалаху")
    ax.set_title(r"пунктир: $p^* = 1 - 1/\kappa$")
    ax.legend()
    return fig


def plot_intervention(curves: pd.DataFrame, mc: pd.DataFrame, t_peak: float) -> Figure:
    """curves: label, t_c, heard (ODE). mc: t_c, mean, sd (Gillespie)."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for label, part in curves.groupby("label"):
        # dashed beta lever, so the identical curves at delta = 0 stay visible
        ax.plot(
            part["t_c"], part["heard"], ls="--" if "beta" in label else "-", label=label
        )
    ax.errorbar(
        mc["t_c"],
        mc["mean"],
        yerr=mc["sd"],
        fmt="o",
        color="black",
        ms=4,
        capsize=3,
        label="Гіллеспі ($\\alpha \\times 4$, $\\delta = 0$)",
    )
    ax.axvline(
        t_peak, color="gray", ls="--", lw=1, label="пік поширювачів без втручання"
    )
    ax.set_xlabel(r"момент втручання $t_c$ (одиниці $1/\alpha$)")
    ax.set_ylabel("частка, що дізналась чутку")
    ax.legend(fontsize=8)
    return fig


def plot_sensitivity(sobol: pd.DataFrame, oat: pd.DataFrame) -> Figure:
    """sobol: output, param, s1, st. oat: output, param, low, high, base."""
    outputs = list(sobol["output"].unique())
    fig, axes = plt.subplots(2, len(outputs), figsize=(4.6 * len(outputs), 6.4))
    for col, name in enumerate(outputs):
        part = sobol[sobol["output"] == name]
        pos = np.arange(len(part))
        axes[0, col].bar(pos - 0.2, part["s1"], 0.4, label="перший порядок $S_i$")
        axes[0, col].bar(pos + 0.2, part["st"], 0.4, label="повний $S_{Ti}$")
        axes[0, col].set_xticks(pos, part["param"])
        axes[0, col].set_title(name)
        one = oat[oat["output"] == name]
        axes[1, col].barh(one["param"], one["high"] - one["low"], color="#72B7B2")
        axes[1, col].set_xlabel("зміна виходу (макс. мінус мін. параметра)")
    axes[0, 0].legend(fontsize=8)
    return fig
