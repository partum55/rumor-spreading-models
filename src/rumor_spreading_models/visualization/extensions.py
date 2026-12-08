"""Figures for forgetting, prebunking, intervention, sensitivity and finite-N effects.

Same look as the core figures (`style.py`). Group colors I, S, R are reserved for
the groups, so models and parameter values use neutral hues here.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rumor_spreading_models.visualization.style import COLORS, MUTED, TEXT

MODEL_COLORS = {"MT": "#8e5ea2", "DK": "#3b3b3b"}
SERIES = ["#8e5ea2", "#c0762b", "#3b3b3b", "#7f8c8d"]
PARAM_LABELS = {
    "rho": r"$\rho$",
    "alpha": r"$\alpha$",
    "s0": r"$s_0$",
    "d": r"$d = \delta/\alpha$",
}


def plot_convergence(data: pd.DataFrame, slope: float) -> Figure:
    """data: N, err_mean, err_sd. Mean sup-norm distance of runs to the ODE vs N."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.errorbar(data["N"], data["err_mean"], yerr=data["err_sd"], fmt="o-", capsize=3)
    ref = data["err_mean"].iloc[0] * np.sqrt(data["N"].iloc[0] / data["N"])
    ax.plot(data["N"], ref, color=MUTED, ls="--", label=r"$N^{-1/2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("розмір популяції $N$")
    ax.set_ylabel(r"$\mathbb{E}\,\sup_t \|X_N(t) - x(t)\|_\infty$")
    ax.set_title(f"нахил у log-log: {slope:.2f}")
    ax.legend()
    return fig


def plot_early_extinction(data: pd.DataFrame) -> Figure:
    """data: model, N, sd_sqrt_n, early_times_n, early_se_times_n."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model, part in data.groupby("model"):
        color = MODEL_COLORS[str(model)]
        axes[0].plot(part["N"], part["sd_sqrt_n"], "o-", color=color, label=model)
        axes[1].errorbar(
            part["N"],
            part["early_times_n"],
            yerr=part["early_se_times_n"],
            fmt="o-",
            capsize=3,
            color=color,
            label=model,
        )
    axes[0].set_ylabel(r"$\sqrt{N}\cdot\mathrm{sd}$ частки, що дізналась")
    axes[0].set_title(r"розкид великих спалахів $\sim N^{-1/2}$")
    axes[1].set_ylabel(r"частка раннього згасання $\times\, N$")
    axes[1].set_title(r"раннє згасання $\sim 1/N$ (DK)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("розмір популяції $N$")
        ax.legend()
    return fig


def plot_final_size_by_model(runs: pd.DataFrame, exact: float) -> Figure:
    """runs: model, heard. Major outbreaks as histograms, early extinctions counted."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    major = runs["heard"] > 0.5 * exact
    bins = np.linspace(
        runs.loc[major, "heard"].min(), runs.loc[major, "heard"].max(), 40
    )
    for model in ("MT", "DK"):
        mine = runs["model"] == model
        early, total = int((mine & ~major).sum()), int(mine.sum())
        ax.hist(
            runs.loc[mine & major, "heard"],
            bins=bins,
            alpha=0.6,
            color=MODEL_COLORS[model],
            label=f"{model} (згасли рано: {early} з {total})",
        )
    ax.axvline(exact, color=TEXT, ls="--", label=r"$R_\infty$ з рівняння")
    ax.set_xlabel("частка тих, хто дізнався чутку")
    ax.set_ylabel("кількість запусків")
    ax.legend(fontsize=10)
    return fig


def plot_forgetting(
    ext: pd.DataFrame, hist: np.ndarray, grid: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Figure:
    """ext: delta_over_beta, p_ext, se. hist: final sizes. grid: (rho, d, R_inf)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].errorbar(
        ext["delta_over_beta"],
        ext["p_ext"],
        yerr=2 * ext["se"],
        fmt="o",
        capsize=3,
        color=SERIES[0],
        label=r"Монте-Карло ($\pm 2$ SE)",
    )
    axes[0].plot([0, 1], [0, 1], color=TEXT, label=r"теорія $\delta/\beta$")
    axes[0].set_xlabel(r"$\delta/\beta$")
    axes[0].set_ylabel("ймовірність згасання")
    axes[0].legend()
    axes[1].hist(hist, bins=40, color=COLORS["R"], alpha=0.85)
    axes[1].set_xlabel("частка тих, хто дізнався чутку")
    axes[1].set_ylabel("кількість запусків")
    axes[1].set_title(r"два піки при $\delta > 0$")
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
    axes[2].grid(False)
    axes[2].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(mesh, ax=axes[2], label=r"$R_\infty$")
    return fig


def plot_prebunk(curve: pd.DataFrame, mc: pd.DataFrame) -> Figure:
    """curve: rho, p, heard, threshold. mc: rho, p, mean, sd."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for color, (rho, part) in zip(SERIES, curve.groupby("rho"), strict=False):
        ax.plot(part["p"], part["heard"], color=color, label=rf"$\rho = {rho:g}$")
        ax.axvline(part["threshold"].iloc[0], color=color, ls=":", lw=1.2)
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
    """curves: lever, delta, t_c, heard (ODE). mc: t_c, mean, sd (Gillespie)."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    delta_color = {0.0: TEXT, 0.5: SERIES[0]}
    lever_text = {"alpha": r"$\alpha \times 4$", "beta": r"$\beta / 4$"}
    for (lever, delta), part in curves.groupby(["lever", "delta"]):
        ax.plot(
            part["t_c"],
            part["heard"],
            color=delta_color[delta],
            ls="-" if lever == "alpha" else "--",
            label=rf"{lever_text[lever]}, $\delta = {delta:g}$",
        )
    ax.errorbar(
        mc["t_c"],
        mc["mean"],
        yerr=mc["sd"],
        fmt="o",
        color=SERIES[1],
        ms=4,
        capsize=3,
        label=r"Гіллеспі ($\alpha \times 4$, $\delta = 0$)",
    )
    ax.axvline(t_peak, color=MUTED, ls=":", label="пік поширювачів без втручання")
    ax.set_xlabel(r"момент втручання $t_c$ (одиниці $1/\alpha$)")
    ax.set_ylabel("частка, що дізналась чутку")
    ax.legend(fontsize=9)
    return fig


def plot_sensitivity(sobol: pd.DataFrame, oat: pd.DataFrame) -> Figure:
    """sobol: output, param, s1, st. oat: output, param, low, high."""
    outputs = list(sobol["output"].unique())
    fig, axes = plt.subplots(2, len(outputs), figsize=(4.8 * len(outputs), 7))
    for col, name in enumerate(outputs):
        part = sobol[sobol["output"] == name]
        pos = np.arange(len(part))
        labels = [PARAM_LABELS[p] for p in part["param"]]
        axes[0, col].bar(
            pos - 0.2, part["s1"], 0.4, color=SERIES[0], label=r"перший порядок $S_i$"
        )
        axes[0, col].bar(
            pos + 0.2, part["st"], 0.4, color=SERIES[1], label=r"повний $S_{Ti}$"
        )
        axes[0, col].set_xticks(pos, labels)
        axes[0, col].set_title(name)
        one = oat[oat["output"] == name]
        axes[1, col].barh(
            [PARAM_LABELS[p] for p in one["param"]],
            one["high"] - one["low"],
            color=SERIES[3],
        )
        axes[1, col].set_xlabel("зміна виходу: макс. мінус мін. параметра")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    return fig
