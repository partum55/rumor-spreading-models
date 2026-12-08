"""Compute each figure's data, save it to results/*.npz and figures/*.png.

Run from the repo root: uv run python experiments/make_figures.py
Every number in the docs should be traceable to a file written here.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from rumor_spreading_models.analysis.equilibria import r_inf_limit  # noqa: E402
from rumor_spreading_models.analysis.sensitivity import (  # noqa: E402
    final_size_by_n,
    sweep_rho,
)
from rumor_spreading_models.models.params import ModelParams  # noqa: E402
from rumor_spreading_models.simulation.monte_carlo import run_monte_carlo  # noqa: E402
from rumor_spreading_models.simulation.network import simulate_network  # noqa: E402
from rumor_spreading_models.simulation.ode import solve_ode  # noqa: E402
from rumor_spreading_models.visualization.network import (  # noqa: E402
    plot_network_final_sizes,
    plot_network_rho_sweep,
)
from rumor_spreading_models.visualization.parameter_maps import (  # noqa: E402
    plot_elasticity,
    plot_final_size_hist,
    plot_rho_sweep,
    plot_spread_by_n,
)
from rumor_spreading_models.visualization.phase_portraits import (  # noqa: E402
    plot_phase_portrait,
)
from rumor_spreading_models.visualization.style import apply_style  # noqa: E402
from rumor_spreading_models.visualization.time_series import (  # noqa: E402
    plot_mc_vs_ode,
    plot_ode_panels,
)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
SEED = 2026


def mt(rho: float) -> ModelParams:
    # alpha = 1, so t is already dimensionless time tau (model_specification.md 3)
    return ModelParams("MT", beta=rho, alpha=1.0)


def save(name: str, fig: Figure, **data: np.ndarray | float | str) -> None:
    np.savez(RESULTS / f"{name}.npz", **data)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"wrote figures/{name}.png, results/{name}.npz")


def ode_time_series() -> None:
    rhos = [0.5, 1.0, 3.0]
    results = [solve_ode(mt(rho), s0=1e-3) for rho in rhos]
    fig = plot_ode_panels(results, tau_max=30)
    save(
        "01_ode_time_series",
        fig,
        rho=np.array(rhos),
        s0=1e-3,
        model="MT",
        r_inf=np.array([r.r_inf for r in results]),
        s_max=np.array([r.s_max for r in results]),
    )


def phase_portrait() -> None:
    s0_values = [0.001, 0.3, 0.5, 0.7, 0.9]
    results = [solve_ode(mt(1.0), s0=s0) for s0 in s0_values]
    fig = plot_phase_portrait(results)
    save("02_phase_portrait", fig, rho=1.0, s0=np.array(s0_values), model="MT")


def rho_sweep() -> None:
    sweep = sweep_rho(np.linspace(0.1, 6, 200))
    mc_rho = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    batches = [
        run_monte_carlo(mt(rho), n_people=2_000, n_runs=40, seed=SEED, n_grid=2)
        for rho in mc_rho
    ]
    mc_mean = np.array([b.r_inf.mean() for b in batches])
    mc_std = np.array([b.r_inf.std() for b in batches])
    fig = plot_rho_sweep(sweep, mc_rho=mc_rho, mc_mean=mc_mean, mc_std=mc_std)
    save(
        "03_rho_sweep",
        fig,
        rho=sweep.rho,
        r_inf=sweep.r_inf,
        s_max=sweep.s_max,
        mc_rho=mc_rho,
        mc_mean=mc_mean,
        mc_std=mc_std,
        n_people=2_000,
        n_runs=40,
        seed=SEED,
    )


def elasticity() -> None:
    sweep = sweep_rho(np.linspace(0.1, 6, 200))
    fig = plot_elasticity(sweep)
    save(
        "04_elasticity",
        fig,
        rho=sweep.rho,
        r_inf_elasticity=sweep.r_inf_elasticity,
        s_max_elasticity=sweep.s_max_elasticity,
    )


def mc_vs_ode() -> None:
    # k grows with N so the ODE limit applies (model_specification.md 6)
    params, n_people, k = mt(1.0), 5_000, 50
    batch = run_monte_carlo(params, n_people=n_people, k=k, n_runs=50, seed=SEED)
    ode = solve_ode(params, s0=k / n_people)
    fig = plot_mc_vs_ode(batch, ode)
    save(
        "05_mc_vs_ode",
        fig,
        t=batch.t,
        mean=batch.mean,
        std=batch.std,
        seeds=batch.seeds,
        n_people=n_people,
        k=k,
        rho=1.0,
    )


def final_size_hist() -> None:
    params, n_people = mt(1.0), 2_000
    batch = run_monte_carlo(params, n_people=n_people, n_runs=300, seed=SEED, n_grid=2)
    label = f"MT, ρ = 1, N = {n_people}, один поширювач, {batch.r_inf.size} запусків"
    fig = plot_final_size_hist(batch.r_inf, limit=r_inf_limit(1.0), label=label)
    save(
        "06_final_size_hist",
        fig,
        r_inf=batch.r_inf,
        seeds=batch.seeds,
        n_people=n_people,
        rho=1.0,
    )


def spread_by_n() -> None:
    by_n = final_size_by_n(
        mt(1.0), n_people=[200, 500, 1_000, 2_000, 5_000, 20_000], n_runs=40, seed=SEED
    )
    # guide line through the data: c = mean of std * sqrt(N)
    reference_c = float(np.mean(by_n.std * np.sqrt(by_n.n_people)))
    fig = plot_spread_by_n(by_n, reference_c=reference_c)
    save(
        "07_spread_by_n",
        fig,
        n_people=by_n.n_people,
        mean=by_n.mean,
        std=by_n.std,
        reference_c=reference_c,
        seed=SEED,
    )


def network_final_sizes() -> None:
    n_people, n_runs, params = 1_000, 60, mt(1.0)
    graphs = {
        "Erdős–Rényi\n⟨k⟩ = 10": nx.erdos_renyi_graph(n_people, 10 / 999, seed=SEED),
        "малий світ\nk = 10, p = 0.1": nx.watts_strogatz_graph(
            n_people, 10, 0.1, seed=SEED
        ),
        "Barabási–Albert\nm = 5": nx.barabasi_albert_graph(n_people, 5, seed=SEED),
    }
    runs = [
        np.array([simulate_network(params, g, seed=s).r_inf for s in range(n_runs)])
        for g in graphs.values()
    ]
    well_mixed = run_monte_carlo(
        params, n_people=n_people, n_runs=n_runs, seed=SEED, n_grid=2
    )
    names = ["без мережі\n(усі з усіма)", *graphs]
    all_runs = [well_mixed.r_inf, *runs]
    fig = plot_network_final_sizes(names, all_runs, limit=r_inf_limit(1.0))
    save(
        "08_network_final_sizes",
        fig,
        names=np.array(names),
        r_inf=np.stack(all_runs),
        n_people=n_people,
        rho=1.0,
        graph_seed=SEED,
    )


def network_rho_sweep() -> None:
    # does the gap to mean-field depend on rho? same graphs as figure 08
    n_people, n_runs = 1_000, 30
    mc_rho = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    graphs = {
        "ER": nx.erdos_renyi_graph(n_people, 10 / 999, seed=SEED),
        "малий світ": nx.watts_strogatz_graph(n_people, 10, 0.1, seed=SEED),
        "BA": nx.barabasi_albert_graph(n_people, 5, seed=SEED),
    }
    # mean over all runs, early extinctions included: the expected reach
    graph_means = {
        name: np.array(
            [
                np.mean(
                    [simulate_network(mt(rho), g, seed=s).r_inf for s in range(n_runs)]
                )
                for rho in mc_rho
            ]
        )
        for name, g in graphs.items()
    }
    sweep = sweep_rho(np.linspace(0.1, 5, 100))
    fig = plot_network_rho_sweep(sweep.rho, sweep.r_inf, mc_rho, graph_means)
    save(
        "16_network_rho_sweep",
        fig,
        mc_rho=mc_rho,
        names=np.array(list(graph_means)),
        means=np.stack(list(graph_means.values())),
        n_people=n_people,
        n_runs=n_runs,
        graph_seed=SEED,
    )


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    apply_style()
    ode_time_series()
    phase_portrait()
    rho_sweep()
    elasticity()
    mc_vs_ode()
    final_size_hist()
    spread_by_n()
    network_final_sizes()
    network_rho_sweep()


if __name__ == "__main__":
    main()
