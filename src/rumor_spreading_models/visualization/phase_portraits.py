"""Phase portrait in the (I, S) triangle with the line of equilibria S = 0."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from rumor_spreading_models.simulation.ode import OdeResult
from rumor_spreading_models.visualization.style import COLORS, MUTED, TEXT


def plot_phase_portrait(results: list[OdeResult]) -> Figure:
    """Trajectories for one rho from several s0; stable and unstable equilibria.

    Equilibria (I*, 0) are stable for I* < 1/(1 + rho) and unstable above it;
    S peaks where trajectories cross I = 1/(1 + rho).
    """
    rho = results[0].params.rho
    i_crit = 1 / (1 + rho)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [1, 0], color=MUTED, linewidth=1)  # boundary I + S = 1
    ax.axvline(i_crit, color=MUTED, linestyle=":", linewidth=1.5)
    ax.annotate(
        "пік S: I = 1/(1+ρ)",
        (i_crit, 0.95),
        xytext=(6, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=10,
    )
    for res in results:
        ax.plot(res.i_frac, res.s_frac, color=COLORS["S"])
        ax.plot(res.i_frac[0], res.s_frac[0], "o", color=COLORS["S"], markersize=8)
    ax.plot([0, i_crit], [0, 0], color=TEXT, linewidth=4, solid_capstyle="butt")
    ax.plot([i_crit, 1], [0, 0], color=TEXT, linewidth=2, linestyle="--")
    ax.annotate("стійкі рівноваги", (i_crit / 2, 0.035), ha="center", fontsize=10)
    ax.annotate("нестійкі", ((1 + i_crit) / 2, 0.035), ha="center", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.01, 1)
    ax.set_xlabel("частка тих, хто не чув, I")
    ax.set_ylabel("частка поширювачів, S")
    ax.set_title(f"ρ = {rho:g}, старт з I + S = 1")
    return fig
