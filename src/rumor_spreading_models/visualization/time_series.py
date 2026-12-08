import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rumor_spreading_models.visualization import COLORS, LABELS


def plot_compartments(data: pd.DataFrame) -> Figure:
    """Columns rho, t, I, S, R; one panel per rho."""
    rhos = sorted(data["rho"].unique())
    fig, axes = plt.subplots(
        1, len(rhos), figsize=(4 * len(rhos), 3.4), sharey=True, squeeze=False
    )
    for ax, rho in zip(axes[0], rhos, strict=True):
        part = data[data["rho"] == rho]
        for group in "ISR":
            ax.plot(part["t"], part[group], color=COLORS[group], label=LABELS[group])
        ax.set_title(rf"$\rho = {rho:g}$")
        ax.set_xlabel(r"час $\tau = \alpha t$ (безрозмірний)")
    axes[0, 0].set_ylabel("частка населення")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.26)  # room under the axis labels for the legend
    fig.legend(handles, labels, loc="lower center", ncol=3)
    return fig


def plot_trajectories_vs_ode(runs: pd.DataFrame, ode: pd.DataFrame) -> Figure:
    """runs: model, run, t, I, S, R; ode: model, t, I, S, R. One panel per model."""
    models = sorted(runs["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.2 * len(models), 3.6), sharey=True, squeeze=False
    )
    for ax, model in zip(axes[0], models, strict=True):
        for _, one in runs[runs["model"] == model].groupby("run"):
            for group in "ISR":
                ax.plot(one["t"], one[group], color=COLORS[group], alpha=0.15, lw=0.8)
        curve = ode[ode["model"] == model]
        for group in "ISR":
            ax.plot(curve["t"], curve[group], color="black", ls="--", lw=1.4)
        ax.set_title(model)
        ax.set_xlabel(r"час $t$ (одиниці $1/\alpha$)")
    axes[0, 0].set_ylabel("частка населення")
    axes[0, 0].plot([], [], color="black", ls="--", label="рівняння (ODE)")
    axes[0, 0].plot([], [], color=COLORS["S"], alpha=0.5, label="запуски Гіллеспі")
    axes[0, 0].legend(loc="center right")
    return fig


def plot_final_size_hist(runs: pd.DataFrame, exact: float) -> Figure:
    """runs: model, heard. Histogram of major outbreaks; early extinctions counted."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    major = runs["heard"] > 0.5 * exact
    bins = np.linspace(
        runs.loc[major, "heard"].min(), runs.loc[major, "heard"].max(), 40
    )
    for model, color in zip(("MT", "DK"), ("#4C78A8", "#F58518"), strict=True):
        mine = runs["model"] == model
        early, total = int((mine & ~major).sum()), int(mine.sum())
        ax.hist(
            runs.loc[mine & major, "heard"],
            bins=bins,
            alpha=0.55,
            color=color,
            label=f"{model} (згасли рано: {early} з {total})",
        )
    ax.axvline(exact, color="black", ls="--", label=r"$R_\infty$ з рівняння")
    ax.set_xlabel("частка тих, хто дізнався чутку")
    ax.set_ylabel("кількість запусків")
    ax.legend(fontsize=8)
    return fig


def plot_convergence(data: pd.DataFrame, slope: float) -> Figure:
    """data: N, err_mean, err_sd. Mean sup-norm distance to the ODE vs N."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.errorbar(data["N"], data["err_mean"], yerr=data["err_sd"], fmt="o-", capsize=3)
    ref = data["err_mean"].iloc[0] * np.sqrt(data["N"].iloc[0] / data["N"])
    ax.plot(data["N"], ref, color="gray", ls="--", label=r"$N^{-1/2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("розмір популяції $N$")
    ax.set_ylabel(r"$\mathbb{E}\,\sup_t \|X_N(t) - x(t)\|_\infty$")
    ax.set_title(f"нахил у log-log: {slope:.2f}")
    ax.legend()
    return fig


def plot_clt(data: pd.DataFrame) -> Figure:
    """data: model, N, sd_sqrt_n, early_times_n, early_se_times_n (Poisson error)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for model, part in data.groupby("model"):
        axes[0].plot(part["N"], part["sd_sqrt_n"], "o-", label=model)
        axes[1].errorbar(
            part["N"],
            part["early_times_n"],
            yerr=part["early_se_times_n"],
            fmt="o-",
            capsize=3,
            label=model,
        )
    axes[0].set_ylabel(r"$\sqrt{N}\cdot\mathrm{sd}$ частки, що дізналась")
    axes[0].set_title("розкид великих спалахів $\\sim N^{-1/2}$")
    axes[1].set_ylabel(r"частка раннього згасання $\times\, N$")
    axes[1].set_title("раннє згасання $\\sim 1/N$ (DK)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("розмір популяції $N$")
        ax.legend()
    return fig
