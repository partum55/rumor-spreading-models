"""Experiments E1-E10: each writes CSV to results/data and PNG to results/figures.

An experiment returns a dict of key numbers for the report. Plotting lives in
`visualization/`, so nothing here draws and nothing there computes results.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rumor_spreading_models.analysis.equilibria import (
    final_size,
    prebunk_threshold,
    s_max,
)
from rumor_spreading_models.analysis.invariants import (
    first_integral,
    first_integral_drift,
)
from rumor_spreading_models.analysis.sensitivity import (
    dr_inf_drho,
    ds_max_drho,
    one_at_a_time,
    sobol_indices,
)
from rumor_spreading_models.analysis.stability import reduced_rhs
from rumor_spreading_models.models import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import run_many, sample_trajectories
from rumor_spreading_models.simulation.ode import OdeResult, solve_ode
from rumor_spreading_models.visualization import save_figure
from rumor_spreading_models.visualization.parameter_maps import (
    plot_forgetting,
    plot_intervention,
    plot_prebunk,
    plot_rho_dependence,
    plot_sensitivity,
)
from rumor_spreading_models.visualization.phase_portraits import plot_phase_portrait
from rumor_spreading_models.visualization.time_series import (
    plot_clt,
    plot_compartments,
    plot_convergence,
    plot_final_size_hist,
    plot_trajectories_vs_ode,
)

RESULTS = Path("results")
SEED = 2026
T_MAX = 1000.0  # in 1/alpha units, long enough for S to fall below 1e-10
S0_LIMIT = 1e-12  # stands for s0 -> 0 in the closed formulas


def _write(frame: pd.DataFrame, name: str) -> None:
    path = RESULTS / "data" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _save(fig: Figure, name: str) -> None:
    save_figure(fig, RESULTS / "figures" / f"{name}.png")


def _peak_time(result: OdeResult) -> float:
    return float(result.t[np.argmax(result.y[1])])


def e1() -> dict[str, float]:
    """Time series I, S, R for several rho (ODE)."""
    frames, numbers = [], {}
    for rho in (0.5, 1.0, 3.0):
        params = ModelParams("MT", N=10_000, beta=rho, alpha=1.0, k=10)
        result = solve_ode(params, t_max=T_MAX, n_points=4001)
        shown = result.t <= result.t[np.argmax(result.y[1] < 1e-4)]  # active phase
        frames.append(
            pd.DataFrame(
                {
                    "rho": rho,
                    "t": result.t[shown],
                    "I": result.y[0, shown],
                    "S": result.y[1, shown],
                    "R": result.y[2, shown],
                }
            )
        )
        numbers[f"r_inf_rho{rho:g}"] = float(result.y[2, -1])
        numbers[f"s_max_rho{rho:g}"] = float(result.y[1].max())
        numbers[f"t_peak_rho{rho:g}"] = _peak_time(result)
    data = pd.concat(frames)
    _write(data, "e1_time_series")
    _save(plot_compartments(data), "e1_time_series")
    return numbers


def e2() -> dict[str, float]:
    """Phase portrait in the (I, S) triangle for rho = 2."""
    rho, n_people = 2.0, 10**6
    axis = np.linspace(0.02, 0.98, 25)
    i_grid, s_grid = np.meshgrid(axis, axis)
    outside = i_grid + s_grid > 1
    di, ds = reduced_rhs(rho, 0.0, i_grid, s_grid)
    h = first_integral(rho, 0.0, i_grid, s_grid)
    for array in (di, ds, h):
        array[outside] = np.nan
    starts = [(0.99, 0.01), (0.9, 0.05), (0.8, 0.2), (0.6, 0.1), (0.5, 0.3), (0.3, 0.2)]
    paths, frames, drift = [], [], 0.0
    for number, (i0, s0) in enumerate(starts):
        params = ModelParams(
            "MT",
            N=n_people,
            beta=rho,
            k=round(s0 * n_people),
            p=round(1 - i0 - s0, 12),
        )
        result = solve_ode(params, t_max=T_MAX, n_points=400)
        paths.append(result.y[:2])
        drift = max(drift, first_integral_drift(rho, 0.0, result.y[0], result.y[1]))
        frames.append(
            pd.DataFrame(
                {"start": number, "t": result.t, "I": result.y[0], "S": result.y[1]}
            )
        )
    _write(pd.concat(frames), "e2_phase_trajectories")
    _save(plot_phase_portrait(rho, i_grid, s_grid, (di, ds), h, paths), "e2_phase")
    return {"isocline_i": 1 / (1 + rho), "h_drift_max": drift}


def e3() -> dict[str, float]:
    """R_inf(rho) and S_max(rho): formulas against Monte Carlo."""
    rhos = np.geomspace(0.05, 8, 200)
    curve = pd.DataFrame(
        {
            "rho": rhos,
            "r_inf": [final_size(r, 0.0, S0_LIMIT) for r in rhos],
            "s_max": [s_max(r, 0.0, 1.0, 0.0) for r in rhos],
        }
    )
    rows = []
    for rho in (0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        runs = run_many(ModelParams("MT", N=1000, beta=rho, k=1), n_runs=200, seed=SEED)
        rows.append(
            {
                "rho": rho,
                "r_mean": runs["heard"].mean(),
                "r_sd": runs["heard"].std(),
                "s_mean": runs["s_peak"].mean(),
                "s_sd": runs["s_peak"].std(),
                "r_formula": final_size(rho, 0.0, S0_LIMIT),
                "s_formula": s_max(rho, 0.0, 1.0, 0.0),
            }
        )
    mc = pd.DataFrame(rows)
    _write(curve, "e3_formulas")
    _write(mc, "e3_monte_carlo")
    _save(plot_rho_dependence(curve, mc), "e3_rho_dependence")
    return {
        "r_inf_rho1": final_size(1.0, 0.0, S0_LIMIT),
        "s_max_rho1": s_max(1.0, 0.0, 1.0, 0.0),
        "dr_inf_drho_rho1": dr_inf_drho(1.0),
        "ds_max_drho_rho1": ds_max_drho(1.0),
        "max_abs_diff_r": float((mc["r_mean"] - mc["r_formula"]).abs().max()),
        "max_abs_diff_s": float((mc["s_mean"] - mc["s_formula"]).abs().max()),
    }


def e4() -> dict[str, float]:
    """Gillespie trajectories over the ODE, and final size histograms MT vs DK."""
    run_frames, ode_frames = [], []
    for model, t_end in (("MT", 20.0), ("DK", 10.0)):
        params = ModelParams(model, N=2000, beta=2.0, k=20)  # fixed s0 = 0.01
        ode = solve_ode(params, t_max=t_end, n_points=201)
        trajectories = sample_trajectories(params, n_runs=30, seed=SEED, grid=ode.t)
        ode_frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "t": ode.t,
                    "I": ode.y[0],
                    "S": ode.y[1],
                    "R": ode.y[2],
                }
            )
        )
        for run, one in enumerate(trajectories):
            run_frames.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "run": run,
                        "t": ode.t,
                        "I": one[0],
                        "S": one[1],
                        "R": one[2],
                    }
                )
            )
    runs, ode = pd.concat(run_frames), pd.concat(ode_frames)
    _write(runs, "e4_trajectories")
    _write(ode, "e4_ode")
    _save(plot_trajectories_vs_ode(runs, ode), "e4_trajectories")
    sizes = pd.concat(
        [
            run_many(ModelParams(m, N=1000, beta=1.0, k=1), n_runs=1000, seed=SEED)
            for m in ("MT", "DK")
        ]
    )
    _write(sizes, "e4_final_size")
    exact = final_size(1.0, 0.0, S0_LIMIT)
    _save(plot_final_size_hist(sizes, exact), "e4_final_size_hist")
    by_model = sizes.groupby("model")["heard"]
    return {
        "mean_heard_MT": float(by_model.mean()["MT"]),
        "mean_heard_DK": float(by_model.mean()["DK"]),
        "sd_heard_MT": float(by_model.std()["MT"]),
        "sd_heard_DK": float(by_model.std()["DK"]),
        "r_inf_formula": exact,
    }


def e5() -> dict[str, float]:
    """Kurtz: distance of single runs to the ODE shrinks like N^(-1/2)."""
    rows = []
    for n_people in (100, 300, 1000, 3000, 10_000):
        params = ModelParams("MT", N=n_people, beta=2.0, k=round(0.01 * n_people))
        ode = solve_ode(params, t_max=20.0, n_points=201)
        runs = sample_trajectories(params, n_runs=30, seed=SEED, grid=ode.t)
        err = np.abs(runs - ode.y).max(axis=(1, 2))
        rows.append({"N": n_people, "err_mean": err.mean(), "err_sd": err.std()})
    data = pd.DataFrame(rows)
    slope = float(np.polyfit(np.log(data["N"]), np.log(data["err_mean"]), 1)[0])
    _write(data, "e5_convergence")
    _save(plot_convergence(data, slope), "e5_convergence")
    return {"loglog_slope": slope}


def e6() -> dict[str, float]:
    """CLT for the final size from one spreader: sd * sqrt(N) is flat."""
    rows = []
    for model in ("MT", "DK"):
        for n_people in (100, 300, 1000, 3000):
            params = ModelParams(model, N=n_people, beta=1.0, k=1)
            heard = run_many(params, n_runs=400, seed=SEED)["heard"]
            rows.append(
                {
                    "model": model,
                    "N": n_people,
                    "mean": heard.mean(),
                    "sd": heard.std(),
                    "sd_sqrt_n": heard.std() * np.sqrt(n_people),
                }
            )
    data = pd.DataFrame(rows)
    _write(data, "e6_clt")
    _save(plot_clt(data), "e6_clt")
    last = data[data["N"] == 3000].set_index("model")["sd_sqrt_n"]
    return {
        "sd_sqrt_n_MT_N3000": float(last["MT"]),
        "sd_sqrt_n_DK_N3000": float(last["DK"]),
    }


def e7() -> dict[str, float]:
    """Forgetting delta: early extinction probability delta/beta, two modes, map."""
    beta, n_runs = 2.0, 400
    rows = []
    for ratio in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):  # near 1 the early/late split blurs
        params = ModelParams("MT", N=500, beta=beta, k=1, delta=ratio * beta)
        p_ext = run_many(params, n_runs=n_runs, seed=SEED)["early"].mean()
        rows.append(
            {
                "delta_over_beta": ratio,
                "p_ext": p_ext,
                "se": np.sqrt(p_ext * (1 - p_ext) / n_runs),
            }
        )
    ext = pd.DataFrame(rows)
    two_modes = run_many(
        ModelParams("MT", N=1000, beta=beta, k=1, delta=0.5 * beta),
        n_runs=1000,
        seed=SEED,
    )
    rho_axis, d_axis = np.linspace(0.05, 4, 120), np.linspace(0.0, 4, 120)
    size = np.array([[final_size(r, d, 0.001) for r in rho_axis] for d in d_axis])
    _write(ext, "e7_extinction")
    _write(two_modes, "e7_two_modes")
    _save(
        plot_forgetting(ext, two_modes["heard"].to_numpy(), (rho_axis, d_axis, size)),
        "e7_forgetting",
    )
    deviation = (ext["p_ext"] - ext["delta_over_beta"]).abs() / ext["se"]
    return {
        "max_deviation_in_se": float(deviation.max()),
        "share_between_modes": float(
            ((two_modes["heard"] > 0.05) & (two_modes["heard"] < 0.3)).mean()
        ),
    }


def e8() -> dict[str, float]:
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
            params = ModelParams(
                "MT", N=n_people, beta=rho, k=round(s0 * n_people), p=p
            )
            heard = run_many(params, n_runs=40, seed=SEED)["heard"]
            rows.append({"rho": rho, "p": p, "mean": heard.mean(), "sd": heard.std()})
    mc = pd.DataFrame(rows)
    _write(curve, "e8_formulas")
    _write(mc, "e8_monte_carlo")
    _save(plot_prebunk(curve, mc), "e8_prebunk")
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
    by_alpha = no_forgetting[no_forgetting["label"].str.startswith(r"$\alpha")]
    by_beta = no_forgetting[no_forgetting["label"].str.startswith(r"$\beta")]
    return float(
        np.abs(by_alpha["heard"].to_numpy() - by_beta["heard"].to_numpy()).max()
    )


def e9() -> dict[str, float]:
    """Cost of a late intervention, and which lever to pull."""
    beta, factor, n_people = 3.0, 4.0, 5000
    rows = []
    for delta in (0.0, 0.5):
        params = ModelParams("MT", N=n_people, beta=beta, k=5, delta=delta)
        for label, lever in (
            (rf"$\alpha \times {factor:g}$, $\delta = {delta:g}$", (beta, factor)),
            (rf"$\beta / {factor:g}$, $\delta = {delta:g}$", (beta / factor, 1.0)),
        ):
            for t_c in np.linspace(0.0, 12.0, 49):
                result = solve_ode(
                    params, t_max=T_MAX, intervention=Intervention(t_c, *lever)
                )
                rows.append(
                    {
                        "label": label,
                        "delta": delta,
                        "t_c": t_c,
                        "heard": result.y[2, -1],
                    }
                )
    curves = pd.DataFrame(rows)
    base = solve_ode(ModelParams("MT", N=n_people, beta=beta, k=5), t_max=T_MAX)
    mc_rows = []
    for t_c in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        params = ModelParams("MT", N=n_people, beta=beta, k=5)
        heard = run_many(
            params, n_runs=30, seed=SEED, intervention=Intervention(t_c, beta, factor)
        )["heard"]
        mc_rows.append({"t_c": t_c, "mean": heard.mean(), "sd": heard.std()})
    mc = pd.DataFrame(mc_rows)
    _write(curves, "e9_curves")
    _write(mc, "e9_monte_carlo")
    t_peak = _peak_time(base)
    _save(plot_intervention(curves, mc, t_peak), "e9_intervention")

    def at(delta: float, lever: str, t_c: float) -> float:
        part = curves[
            (curves["delta"] == delta) & curves["label"].str.startswith(lever)
        ]
        return float(part.loc[(part["t_c"] - t_c).abs().idxmin(), "heard"])

    return {
        "heard_no_intervention": float(base.y[2, -1]),
        "t_peak": t_peak,
        "heard_alpha_tc2": at(0.0, r"$\alpha", 2.0),
        "heard_beta_tc2": at(0.0, r"$\beta", 2.0),
        "heard_alpha_tc2_delta0.5": at(0.5, r"$\alpha", 2.0),
        "heard_beta_tc2_delta0.5": at(0.5, r"$\beta", 2.0),
        "max_abs_diff_levers_delta0": _lever_gap(curves),
    }


SENS_NAMES = ["rho", "alpha", "s0", "d"]
SENS_BOUNDS = np.array([[0.5, 4.0], [0.5, 2.0], [0.001, 0.05], [0.0, 0.4]])
SENS_BASE = np.array([2.0, 1.0, 0.01, 0.1])
SENS_N = 10**6  # population for the ODE; s0 is rounded to k / SENS_N


def _quantize_s0(s0: float) -> tuple[int, float]:
    k = round(s0 * SENS_N)
    return k, k / SENS_N


def _sens_heard(x: np.ndarray) -> np.ndarray:
    return np.array([final_size(rho, d, _quantize_s0(s0)[1]) for rho, _, s0, d in x])


def _sens_s_max(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            s_max(rho, d, 1 - _quantize_s0(s0)[1], _quantize_s0(s0)[1])
            for rho, _, s0, d in x
        ]
    )


def _sens_t_peak(x: np.ndarray) -> np.ndarray:
    out = np.empty(len(x))
    for row, (rho, alpha, s0, d) in enumerate(x):
        # alpha only sets the time unit, so solve with alpha = 1 and rescale
        params = ModelParams("MT", N=SENS_N, beta=rho, k=_quantize_s0(s0)[0], delta=d)
        out[row] = _peak_time(solve_ode(params, t_max=600.0, n_points=6001)) / alpha
    return out


def e10() -> dict[str, float]:
    """Sensitivity: Sobol indices and one-at-a-time ranges."""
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
    _write(sobol, "e10_sobol")
    _write(oat, "e10_oat")
    _save(plot_sensitivity(sobol, oat), "e10_sensitivity")
    heard, peak = [], []
    for scale in (0.5, 1.0, 2.0, 4.0):  # (beta, alpha) -> c * (beta, alpha)
        point = np.array([[2.0, scale, 0.01, 0.1]])
        heard.append(_sens_heard(point)[0])
        peak.append(_sens_t_peak(point)[0] * scale)
    numbers["scaling_heard_spread"] = float(np.ptp(heard))
    numbers["scaling_t_peak_rel_spread"] = float(np.ptp(peak) / np.mean(peak))
    return numbers


EXPERIMENTS = {
    f"e{n}": f for n, f in enumerate((e1, e2, e3, e4, e5, e6, e7, e8, e9, e10), 1)
}


def run(names: list[str]) -> pd.DataFrame:
    """Run experiments by name ('all' for every one), refresh key_numbers.csv."""
    matplotlib.use("Agg")  # figures go to files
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
    path = RESULTS / "data" / "key_numbers.csv"
    old = (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame(columns=["experiment", "name", "value"])
    )
    numbers = pd.concat([old[~old["experiment"].isin(chosen)], pd.DataFrame(rows)])
    _write(numbers.sort_values(["experiment", "name"]), "key_numbers")
    return numbers
