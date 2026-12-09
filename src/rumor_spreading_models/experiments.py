"""Every experiment of the project: one function per figure.

Run: uv run rumor-spreading-models [names...] (all by default).
Core figures 01-08 and 16 (ODE, phase portrait, rho sweep, Monte Carlo, networks)
save their data to results/NN_name.npz; extensions 09-14 (finite N, forgetting,
prebunking, intervention, sensitivity) save results/NN_name.csv; `spread_gif` writes
figures/15_rumor_spread.gif only. Each returns a dict of key numbers that goes to
results/key_numbers.csv. Plotting lives in `visualization/`.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rumor_spreading_models.analysis.equilibria import (
    final_size,
    prebunk_threshold,
    r_inf_limit,
    s_max_from_state,
)
from rumor_spreading_models.analysis.global_sensitivity import (
    one_at_a_time,
    sobol_indices,
)
from rumor_spreading_models.analysis.sensitivity import final_size_by_n, sweep_rho
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo,
)
from rumor_spreading_models.simulation.network import (
    IGNORANT,
    replay,
    simulate_network,
    simulate_network_events,
)
from rumor_spreading_models.simulation.ode import solve_ode
from rumor_spreading_models.visualization import save_figure
from rumor_spreading_models.visualization.extensions import (
    plot_convergence,
    plot_early_extinction,
    plot_final_size_by_model,
    plot_forgetting,
    plot_intervention,
    plot_prebunk,
    plot_sensitivity,
)
from rumor_spreading_models.visualization.network import (
    plot_network_final_sizes,
    plot_network_rho_sweep,
)
from rumor_spreading_models.visualization.parameter_maps import (
    plot_elasticity,
    plot_final_size_hist,
    plot_rho_sweep,
    plot_spread_by_n,
)
from rumor_spreading_models.visualization.phase_portraits import plot_phase_portrait
from rumor_spreading_models.visualization.spread_animation import animate_spread
from rumor_spreading_models.visualization.style import apply_style
from rumor_spreading_models.visualization.time_series import (
    plot_mc_vs_ode,
    plot_ode_panels,
)

ROOT = Path(__file__).resolve().parents[2]
SEED = 2026
GIF_SEED = 3  # graph, layout and run of the slide GIF
MAJOR = 0.5  # a run is a major outbreak if it reaches this share of the limit R_inf


def _write(frame: pd.DataFrame, name: str) -> None:
    path = ROOT / "results" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _save(fig: Figure, name: str) -> None:
    save_figure(fig, ROOT / "figures" / f"{name}.png")


def _save_npz(name: str, fig: Figure, **data: np.ndarray | float | str) -> None:
    path = ROOT / "results" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    _save(fig, name)


def _mt(beta: float, delta: float = 0.0) -> ModelParams:
    # alpha = 1, so beta is rho and t is dimensionless time tau
    return ModelParams("MT", beta=beta, alpha=1.0, delta=delta)


def _batch(
    params: ModelParams, *, n_people: int, k: int, n_runs: int, **kw: object
) -> MonteCarloResult:
    """Summaries only: a two-point grid skips the trajectory storage."""
    return run_monte_carlo(
        params, n_people=n_people, k=k, n_runs=n_runs, seed=SEED, n_grid=2, **kw
    )


def ode_time_series() -> dict[str, float]:
    rhos = [0.5, 1.0, 3.0]
    results = [solve_ode(_mt(rho), s0=1e-3) for rho in rhos]
    fig = plot_ode_panels(results, tau_max=30)
    _save_npz(
        "01_ode_time_series",
        fig,
        rho=np.array(rhos),
        s0=1e-3,
        model="MT",
        r_inf=np.array([r.r_inf for r in results]),
        s_max=np.array([r.s_max for r in results]),
    )
    numbers = {}
    for rho, res in zip(rhos, results, strict=True):
        numbers[f"r_inf_rho{rho:g}"] = res.r_inf
        numbers[f"s_max_rho{rho:g}"] = res.s_max
    return numbers


def phase_portrait() -> dict[str, float]:
    s0_values = [0.001, 0.3, 0.5, 0.7, 0.9]
    results = [solve_ode(_mt(1.0), s0=s0) for s0 in s0_values]
    fig = plot_phase_portrait(results)
    _save_npz("02_phase_portrait", fig, rho=1.0, s0=np.array(s0_values), model="MT")
    return {}


def rho_sweep() -> dict[str, float]:
    sweep = sweep_rho(np.linspace(0.1, 6, 200))
    mc_rho = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    batches = [
        run_monte_carlo(_mt(rho), n_people=2_000, n_runs=40, seed=SEED, n_grid=2)
        for rho in mc_rho
    ]
    mc_mean = np.array([b.r_inf.mean() for b in batches])
    mc_std = np.array([b.r_inf.std() for b in batches])
    fig = plot_rho_sweep(sweep, mc_rho=mc_rho, mc_mean=mc_mean, mc_std=mc_std)
    _save_npz(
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
    pairs = zip(mc_rho, mc_mean, strict=True)
    return {f"mc_mean_rho{rho:g}": float(mean) for rho, mean in pairs}


def elasticity() -> dict[str, float]:
    sweep = sweep_rho(np.linspace(0.1, 6, 200))
    fig = plot_elasticity(sweep)
    _save_npz(
        "04_elasticity",
        fig,
        rho=sweep.rho,
        r_inf_elasticity=sweep.r_inf_elasticity,
        s_max_elasticity=sweep.s_max_elasticity,
    )
    return {
        f"r_inf_elasticity_rho{rho:g}": float(
            np.interp(rho, sweep.rho, sweep.r_inf_elasticity)
        )
        for rho in (0.5, 1.0, 2.0, 5.0)
    }


def mc_vs_ode() -> dict[str, float]:
    # k grows with N so the ODE limit applies (model_specification.md 6)
    params, n_people, k = _mt(1.0), 5_000, 50
    batch = run_monte_carlo(params, n_people=n_people, k=k, n_runs=50, seed=SEED)
    ode = solve_ode(params, s0=k / n_people)
    fig = plot_mc_vs_ode(batch, ode)
    _save_npz(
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
    return {}


def final_size_hist() -> dict[str, float]:
    params, n_people = _mt(1.0), 2_000
    batch = run_monte_carlo(params, n_people=n_people, n_runs=300, seed=SEED, n_grid=2)
    label = f"MT, ρ = 1, N = {n_people}, один поширювач, {batch.r_inf.size} запусків"
    fig = plot_final_size_hist(batch.r_inf, limit=r_inf_limit(1.0), label=label)
    _save_npz(
        "06_final_size_hist",
        fig,
        r_inf=batch.r_inf,
        seeds=batch.seeds,
        n_people=n_people,
        rho=1.0,
    )
    return {"mean": float(batch.r_inf.mean()), "std": float(batch.r_inf.std())}


def spread_by_n() -> dict[str, float]:
    by_n = final_size_by_n(
        _mt(1.0), n_people=[200, 500, 1_000, 2_000, 5_000, 20_000], n_runs=40, seed=SEED
    )
    # guide line through the data: c = mean of std * sqrt(N)
    reference_c = float(np.mean(by_n.std * np.sqrt(by_n.n_people)))
    fig = plot_spread_by_n(by_n, reference_c=reference_c)
    _save_npz(
        "07_spread_by_n",
        fig,
        n_people=by_n.n_people,
        mean=by_n.mean,
        std=by_n.std,
        reference_c=reference_c,
        seed=SEED,
    )
    return {"std_sqrt_n": reference_c}


def network_final_sizes() -> dict[str, float]:
    n_people, n_runs, params = 1_000, 60, _mt(1.0)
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
    _save_npz(
        "08_network_final_sizes",
        fig,
        names=np.array(names),
        r_inf=np.stack(all_runs),
        n_people=n_people,
        rho=1.0,
        graph_seed=SEED,
    )
    keys = ["well_mixed", "er", "small_world", "ba"]
    numbers = {}
    for key, r_inf in zip(keys, all_runs, strict=True):
        numbers[f"mean_{key}"] = float(r_inf.mean())
        numbers[f"early_ext_{key}"] = float((r_inf < 0.05).sum())  # runs out of 60
    return numbers


def network_rho_sweep() -> dict[str, float]:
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
                    [simulate_network(_mt(rho), g, seed=s).r_inf for s in range(n_runs)]
                )
                for rho in mc_rho
            ]
        )
        for name, g in graphs.items()
    }
    sweep = sweep_rho(np.linspace(0.1, 5, 100))
    fig = plot_network_rho_sweep(sweep.rho, sweep.r_inf, mc_rho, graph_means)
    _save_npz(
        "16_network_rho_sweep",
        fig,
        mc_rho=mc_rho,
        names=np.array(list(graph_means)),
        means=np.stack(list(graph_means.values())),
        n_people=n_people,
        n_runs=n_runs,
        graph_seed=SEED,
    )
    keys = {"ER": "er", "малий світ": "small_world", "BA": "ba"}
    return {
        f"mean_{keys[name]}_rho{rho:g}": float(m)
        for name, means in graph_means.items()
        for rho, m in zip(mc_rho, means, strict=True)
    }


def network_early_extinction() -> dict[str, float]:
    """Early extinction on graphs does not fade with N (analytical_analysis.md, 10)."""
    n_runs, rows = 400, []
    for n_people in (500, 1_000, 2_000):
        graphs = {
            "er": nx.erdos_renyi_graph(n_people, 10 / (n_people - 1), seed=SEED),
            "small_world": nx.watts_strogatz_graph(n_people, 10, 0.1, seed=SEED),
            "ba": nx.barabasi_albert_graph(n_people, 5, seed=SEED),
        }
        for name, g in graphs.items():
            r_inf = np.array(
                [simulate_network(_mt(1.0), g, seed=s).r_inf for s in range(n_runs)]
            )
            rows.append(
                {"graph": name, "n_people": n_people, "early": np.mean(r_inf < 0.1)}
            )
    table = pd.DataFrame(rows)
    _write(table, "17_network_early_extinction")
    return {
        f"early_{row.graph}_N{row.n_people}": float(row.early)
        for row in table.itertuples()
    }


def ba_gap() -> dict[str, float]:
    """Who stays ignorant on BA at rho = 5, where the gap to mean-field remains."""
    n_runs = 30
    g = nx.barabasi_albert_graph(1_000, 5, seed=SEED)  # the graph of figure 16
    degree = np.array([d for _, d in sorted(g.degree())])
    # chance that one call of a random neighbour picks this node, averaged
    nb_inv_degree = np.array([np.mean([1 / degree[u] for u in g[v]]) for v in g])
    r_inf, missed = [], []  # missed: (n_major_runs, n_people)
    for s in range(n_runs):
        run = simulate_network_events(_mt(5.0), g, seed=s)
        r_inf.append(run.result.r_inf)
        if run.result.r_inf >= 0.1:
            missed.append(replay(run.initial_state, run.events) == IGNORANT)
    r_inf, missed = np.array(r_inf), np.array(missed).mean(axis=0)
    leaves = degree == degree.min()
    hub_nb = leaves & (nb_inv_degree <= np.quantile(nb_inv_degree[leaves], 0.25))
    small_nb = leaves & (nb_inv_degree >= np.quantile(nb_inv_degree[leaves], 0.75))
    _write(
        pd.DataFrame(
            {"degree": degree, "nb_inv_degree": nb_inv_degree, "missed": missed}
        ),
        "18_ba_gap_by_node",
    )
    return {
        "mean_all": float(r_inf.mean()),
        "mean_major": float(r_inf[r_inf >= 0.1].mean()),
        "n_early": float(np.sum(r_inf < 0.1)),
        "share_min_degree": float(leaves.mean()),
        "missed_min_degree": float(missed[leaves].mean()),
        "missed_degree_over_20": float(missed[degree > 20].mean()),
        "missed_share_degree_le_7": float(missed[degree <= 7].sum() / missed.sum()),
        "missed_min_degree_hub_neighbours": float(missed[hub_nb].mean()),
        "missed_min_degree_small_neighbours": float(missed[small_nb].mean()),
        "corr_missed_nb_inv_degree": float(
            np.corrcoef(missed[leaves], nb_inv_degree[leaves])[0, 1]
        ),
    }


def kurtz() -> dict[str, float]:
    """Kurtz: distance of single runs to the ODE shrinks like N^(-1/2)."""
    rows = []
    for n_people in (100, 300, 1000, 3000, 10_000):
        k = round(0.01 * n_people)  # fixed s0 = 0.01, not k = 1
        mc = run_monte_carlo(
            _mt(2.0), n_people=n_people, k=k, n_runs=30, seed=SEED, n_grid=401
        )
        ode = solve_ode(_mt(2.0), s0=k / n_people, n_points=20_001)
        keep = mc.t <= 20.0
        exact = np.stack(
            [
                np.interp(mc.t[keep], ode.t, y)
                for y in (ode.i_frac, ode.s_frac, ode.r_frac)
            ]
        )
        err = np.abs(mc.fractions[:, :, keep] - exact).max(axis=(1, 2))
        rows.append({"N": n_people, "err_mean": err.mean(), "err_sd": err.std(ddof=1)})
    data = pd.DataFrame(rows)
    slope = float(np.polyfit(np.log(data["N"]), np.log(data["err_mean"]), 1)[0])
    _write(data, "09_kurtz")
    _save(plot_convergence(data, slope), "09_kurtz")
    return {"loglog_slope": slope}


def early_extinction() -> dict[str, float]:
    """From one spreader: spread of major outbreaks ~ N^-1/2, early extinction ~ 1/N."""
    exact = r_inf_limit(1.0)
    rows, sizes = [], []
    for model in ("MT", "DK"):
        for n_people, n_runs in ((100, 20_000), (300, 10_000), (1000, 5000)):
            mc = _batch(
                ModelParams(model, beta=1.0, alpha=1.0),
                n_people=n_people,
                k=1,
                n_runs=n_runs,
            )
            major = mc.r_inf > MAJOR * exact
            sd = mc.r_inf[major].std(ddof=1)
            rows.append(
                {
                    "model": model,
                    "N": n_people,
                    "runs": n_runs,
                    "early": int((~major).sum()),
                    "early_times_n": (~major).mean() * n_people,
                    "early_se_times_n": np.sqrt((~major).sum()) / n_runs * n_people,
                    "mean_major": mc.r_inf[major].mean(),
                    "sd_major": sd,
                    "sd_sqrt_n": sd * np.sqrt(n_people),
                    "sd_all": mc.r_inf.std(ddof=1),
                }
            )
            if n_people == 1000:
                sizes.append(pd.DataFrame({"model": model, "heard": mc.r_inf}))
    data, size_frame = pd.DataFrame(rows), pd.concat(sizes)
    _write(data, "10_early_extinction")
    _write(size_frame, "10b_final_size_n1000")
    _save(plot_early_extinction(data), "10_early_extinction")
    _save(plot_final_size_by_model(size_frame, exact), "10b_final_size_by_model")
    numbers = {"r_inf_formula": exact}
    for _, row in data[data["N"] == 1000].iterrows():
        for key in ("early", "mean_major", "sd_major", "sd_all", "sd_sqrt_n"):
            numbers[f"{key}_{row['model']}_N1000"] = float(row[key])
    for _, row in data[data["N"] == 100].iterrows():
        numbers[f"early_times_n_{row['model']}_N100"] = float(row["early_times_n"])
    return numbers


def forgetting() -> dict[str, float]:
    """Forgetting delta: early extinction probability delta/beta, two modes, map."""
    beta, n_runs = 2.0, 400
    rows = []
    for ratio in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):  # near 1 the early/late split blurs
        mc = _batch(_mt(beta, ratio * beta), n_people=500, k=1, n_runs=n_runs)
        p_ext = float((mc.r_inf < 0.05).mean())
        rows.append(
            {
                "delta_over_beta": ratio,
                "p_ext": p_ext,
                "se": float(np.sqrt(p_ext * (1 - p_ext) / n_runs)),
            }
        )
    ext = pd.DataFrame(rows)
    two_modes = _batch(_mt(beta, 0.5 * beta), n_people=1000, k=1, n_runs=1000).r_inf
    rho_axis, d_axis = np.linspace(0.05, 4, 120), np.linspace(0.0, 4, 120)
    size = np.array([[final_size(r, d, 0.001) for r in rho_axis] for d in d_axis])
    _write(ext, "11_forgetting_extinction")
    _write(pd.DataFrame({"heard": two_modes}), "11_forgetting_two_modes")
    _save(plot_forgetting(ext, two_modes, (rho_axis, d_axis, size)), "11_forgetting")
    deviation = (ext["p_ext"] - ext["delta_over_beta"]).abs() / ext["se"]
    return {
        "max_deviation_in_se": float(deviation.max()),
        "share_between_modes": float(((two_modes > 0.05) & (two_modes < 0.3)).mean()),
    }


def prebunk() -> dict[str, float]:
    """Prebunking: fraction that hears the rumor against initial stiflers p."""
    s0, n_people = 0.01, 2000
    ps = np.linspace(0.0, 0.9, 91)
    curve = pd.DataFrame(
        [
            {
                "rho": rho,
                "p": p,
                "heard": final_size(rho, 0.0, s0, p),
                "threshold": prebunk_threshold(rho, 0.0),
            }
            for rho in (1.0, 2.0, 4.0)
            for p in ps
        ]
    )
    rows = []
    for rho in (1.0, 2.0, 4.0):
        for p in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8):
            mc = _batch(
                _mt(rho), n_people=n_people, k=round(s0 * n_people), n_runs=40, p=p
            )
            rows.append(
                {
                    "rho": rho,
                    "p": p,
                    "mean": mc.r_inf.mean(),
                    "sd": mc.r_inf.std(ddof=1),
                }
            )
    mc_frame = pd.DataFrame(rows)
    _write(curve, "12_prebunk_formulas")
    _write(mc_frame, "12_prebunk_monte_carlo")
    _save(plot_prebunk(curve, mc_frame), "12_prebunk")
    return {
        "p_star_rho1": prebunk_threshold(1.0, 0.0),
        "p_star_rho2": prebunk_threshold(2.0, 0.0),
        "p_star_rho4": prebunk_threshold(4.0, 0.0),
        "heard_rho2_p0": final_size(2.0, 0.0, s0),
        "heard_rho2_p0.5": final_size(2.0, 0.0, s0, 0.5),
    }


def _lever_gap(curves: pd.DataFrame) -> float:
    """Largest difference between the alpha-lever and beta-lever curves, delta = 0."""
    no_forgetting = curves[curves["delta"] == 0.0]
    by_alpha = no_forgetting[no_forgetting["lever"] == "alpha"]["heard"].to_numpy()
    by_beta = no_forgetting[no_forgetting["lever"] == "beta"]["heard"].to_numpy()
    return float(np.abs(by_alpha - by_beta).max())


def intervention() -> dict[str, float]:
    """Cost of a late intervention, and which lever to pull."""
    beta, factor, s0 = 3.0, 4.0, 0.001
    levers = {
        "alpha": (beta, factor),
        "beta": (beta / factor, 1.0),
    }  # new (beta, alpha)
    rows = []
    for delta in (0.0, 0.5):
        for lever, rates in levers.items():
            for t_c in np.linspace(0.0, 12.0, 49):
                res = solve_ode(
                    _mt(beta, delta), s0=s0, intervention=Intervention(t_c, *rates)
                )
                rows.append(
                    {"lever": lever, "delta": delta, "t_c": t_c, "heard": res.r_inf}
                )
    curves = pd.DataFrame(rows)
    base = solve_ode(_mt(beta), s0=s0)
    mc_rows = []
    for t_c in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        mc = _batch(
            _mt(beta),
            n_people=5000,
            k=5,
            n_runs=30,
            intervention=Intervention(t_c, beta, factor),
        )
        mc_rows.append(
            {"t_c": t_c, "mean": mc.r_inf.mean(), "sd": mc.r_inf.std(ddof=1)}
        )
    mc_frame = pd.DataFrame(mc_rows)
    _write(curves, "13_intervention_curves")
    _write(mc_frame, "13_intervention_monte_carlo")
    _save(plot_intervention(curves, mc_frame, base.t_peak), "13_intervention")

    def at(delta: float, lever: str, t_c: float) -> float:
        part = curves[(curves["delta"] == delta) & (curves["lever"] == lever)]
        return float(part.loc[(part["t_c"] - t_c).abs().idxmin(), "heard"])

    return {
        "heard_no_intervention": base.r_inf,
        "t_peak": base.t_peak,
        "heard_alpha_tc2": at(0.0, "alpha", 2.0),
        "heard_beta_tc2": at(0.0, "beta", 2.0),
        "heard_alpha_tc2_delta0.5": at(0.5, "alpha", 2.0),
        "heard_beta_tc2_delta0.5": at(0.5, "beta", 2.0),
        "max_abs_diff_levers_delta0": _lever_gap(curves),
    }


SENS_NAMES = ["rho", "alpha", "s0", "d"]
SENS_BOUNDS = np.array([[0.5, 4.0], [0.5, 2.0], [0.001, 0.05], [0.0, 0.4]])
SENS_BASE = np.array([2.0, 1.0, 0.01, 0.1])


def _sens_heard(x: np.ndarray) -> np.ndarray:
    return np.array([final_size(rho, d, s0) for rho, _, s0, d in x])


def _sens_s_max(x: np.ndarray) -> np.ndarray:
    return np.array([s_max_from_state(rho, d, 1 - s0, s0) for rho, _, s0, d in x])


def _sens_t_peak(x: np.ndarray) -> np.ndarray:
    # alpha only sets the time unit: solve with alpha = 1 and rescale the time
    return np.array(
        [
            solve_ode(_mt(rho, d), s0=s0, n_points=2).t_peak / alpha
            for rho, alpha, s0, d in x
        ]
    )


def sensitivity() -> dict[str, float]:
    """Sobol indices and one-at-a-time ranges over (rho, alpha, s0, d)."""
    outputs: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "частка, що дізналась": _sens_heard,
        "$S_{\\max}$": _sens_s_max,
        "час піку $t_{peak}$": _sens_t_peak,
    }
    sobol_rows, oat_rows, numbers = [], [], {}
    for name, f in outputs.items():
        first, total = sobol_indices(f, SENS_BOUNDS, n_base=512, seed=SEED)
        ranges = one_at_a_time(f, SENS_BOUNDS, SENS_BASE)
        for j, param in enumerate(SENS_NAMES):
            sobol_rows.append(
                {"output": name, "param": param, "s1": first[j], "st": total[j]}
            )
            oat_rows.append(
                {
                    "output": name,
                    "param": param,
                    "low": ranges[j, 0],
                    "high": ranges[j, 1],
                }
            )
            numbers[f"sobol_s1_{param}_{name}"] = float(first[j])
    sobol, oat = pd.DataFrame(sobol_rows), pd.DataFrame(oat_rows)
    _write(sobol, "14_sensitivity_sobol")
    _write(oat, "14_sensitivity_oat")
    _save(plot_sensitivity(sobol, oat), "14_sensitivity")
    heard, peak = [], []
    for scale in (
        0.5,
        1.0,
        2.0,
        4.0,
    ):  # (beta, alpha, delta) -> c * (beta, alpha, delta)
        res = solve_ode(
            ModelParams("MT", beta=2.0 * scale, alpha=scale, delta=0.1 * scale),
            s0=0.01,
            n_points=2,
        )
        heard.append(res.r_inf)
        peak.append(res.t_peak * scale)
    numbers["scaling_heard_spread"] = float(np.ptp(heard))
    numbers["scaling_t_peak_rel_spread"] = float(np.ptp(peak) / np.mean(peak))
    return numbers


def spread_gif() -> dict[str, float]:
    """GIF for the slides: one rumor on a hub network next to the mean-field curves.

    Barabasi-Albert graph, 200 people, MT with rho = 3, one initial spreader. This is
    the app's "bank panic" scenario, so the slide and the site show the same story.
    The seed is picked so that the rumor takes off (a run can also die in its first
    calls); the mean-field limit sits well above the network result, which is the
    point of showing both.
    """
    n_people, seed = 200, GIF_SEED
    params = _mt(3.0)
    graph = nx.barabasi_albert_graph(n_people, 2, seed=seed)
    run = simulate_network_events(params, graph, k=1, seed=seed)
    mean_field = solve_ode(params, s0=1 / n_people)
    layout = nx.spring_layout(graph, seed=seed)
    positions = np.array([layout[v] for v in range(n_people)])
    animate_spread(
        run,
        positions,
        np.array(graph.edges),
        ROOT / "figures" / "15_rumor_spread.gif",
        reference=mean_field,
    )
    return {
        "gif_r_inf": float(run.result.r_inf),
        "gif_r_inf_mean_field": float(mean_field.r_inf),
    }


EXPERIMENTS = {
    f.__name__: f
    for f in (
        ode_time_series,
        phase_portrait,
        rho_sweep,
        elasticity,
        mc_vs_ode,
        final_size_hist,
        spread_by_n,
        network_final_sizes,
        network_rho_sweep,
        network_early_extinction,
        ba_gap,
        kurtz,
        early_extinction,
        forgetting,
        prebunk,
        intervention,
        sensitivity,
        spread_gif,
    )
}


def run(names: list[str]) -> pd.DataFrame:
    """Run experiments by name ('all' for every one), refresh key_numbers.csv."""
    matplotlib.use("Agg")  # figures go to files
    apply_style()
    chosen = list(EXPERIMENTS) if "all" in names else names
    unknown = [name for name in chosen if name not in EXPERIMENTS]
    if unknown:
        raise ValueError(
            f"unknown experiments {unknown}, choose from {list(EXPERIMENTS)}"
        )
    rows = []
    for name in chosen:
        for key, value in EXPERIMENTS[name]().items():
            rows.append({"experiment": name, "name": key, "value": value})
    path = ROOT / "results" / "key_numbers.csv"
    columns = ["experiment", "name", "value"]
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    numbers = pd.concat([old[~old["experiment"].isin(chosen)], pd.DataFrame(rows)])
    _write(numbers.sort_values(["experiment", "name"]), "key_numbers")
    return numbers
