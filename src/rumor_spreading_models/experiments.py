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
    r_inf_limit,
    s_max_from_state,
    s_max_limit,
)
from rumor_spreading_models.analysis.global_sensitivity import (
    one_at_a_time,
    sobol_indices,
)
from rumor_spreading_models.analysis.invariants import (
    first_integral,
    first_integral_drift,
)
from rumor_spreading_models.analysis.sensitivity import dr_inf_drho, ds_max_drho
from rumor_spreading_models.analysis.stability import reduced_rhs
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo,
)
from rumor_spreading_models.simulation.ode import solve_ode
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
MAJOR = 0.5  # a run is a major outbreak if it reaches this share of the limit R_inf


def _write(frame: pd.DataFrame, name: str) -> None:
    path = RESULTS / "data" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _save(fig: Figure, name: str) -> None:
    save_figure(fig, RESULTS / "figures" / f"{name}.png")


def _mt(beta: float, delta: float = 0.0) -> ModelParams:
    return ModelParams("MT", beta=beta, alpha=1.0, delta=delta)


def _batch(
    params: ModelParams, *, n_people: int, k: int, n_runs: int, **kw: object
) -> MonteCarloResult:
    """Summaries only: a two-point grid skips the trajectory storage."""
    return run_monte_carlo(
        params, n_people=n_people, k=k, n_runs=n_runs, seed=SEED, n_grid=2, **kw
    )


def _trajectory_frame(
    mc: MonteCarloResult, model: str, keep: np.ndarray
) -> pd.DataFrame:
    """Long format of every run on the grid points selected by `keep`."""
    frames = []
    for run, one in enumerate(mc.fractions):
        frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "run": run,
                    "t": mc.t[keep],
                    "I": one[0, keep],
                    "S": one[1, keep],
                    "R": one[2, keep],
                }
            )
        )
    return pd.concat(frames)


def e1() -> dict[str, float]:
    """Time series I, S, R for several rho (ODE)."""
    frames, numbers = [], {}
    for rho in (0.5, 1.0, 3.0):
        res = solve_ode(_mt(rho), s0=0.001, n_points=4001)
        shown = res.t <= res.t[np.argmax(res.s_frac < 1e-4)]  # active phase only
        frames.append(
            pd.DataFrame(
                {
                    "rho": rho,
                    "t": res.t[shown],
                    "I": res.i_frac[shown],
                    "S": res.s_frac[shown],
                    "R": res.r_frac[shown],
                }
            )
        )
        numbers[f"r_inf_rho{rho:g}"] = res.r_inf
        numbers[f"s_max_rho{rho:g}"] = res.s_max
        numbers[f"t_peak_rho{rho:g}"] = res.t_peak
    data = pd.concat(frames)
    _write(data, "e1_time_series")
    _save(plot_compartments(data), "e1_time_series")
    return numbers


def e2() -> dict[str, float]:
    """Phase portrait in the (I, S) triangle for rho = 2."""
    rho = 2.0
    axis = np.linspace(0.02, 0.98, 25)
    i_grid, s_grid = np.meshgrid(axis, axis)
    outside = i_grid + s_grid > 1
    di, ds = reduced_rhs(rho, 0.0, i_grid, s_grid)
    h = first_integral(i_grid, s_grid, rho)
    for array in (di, ds, h):
        array[outside] = np.nan
    starts = [(0.99, 0.01), (0.9, 0.05), (0.8, 0.2), (0.6, 0.1), (0.5, 0.3), (0.3, 0.2)]
    paths, frames, drift = [], [], 0.0
    for number, (i0, s0) in enumerate(starts):
        res = solve_ode(_mt(rho), s0=s0, p=round(1 - i0 - s0, 12), n_points=400)
        paths.append(np.stack([res.i_frac, res.s_frac]))
        drift = max(drift, first_integral_drift(res.i_frac, res.s_frac, rho))
        frames.append(
            pd.DataFrame(
                {"start": number, "t": res.t, "I": res.i_frac, "S": res.s_frac}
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
            "r_inf": [r_inf_limit(r) for r in rhos],
            "s_max": [s_max_limit(r) for r in rhos],
        }
    )
    rows = []
    for rho in (0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        mc = _batch(_mt(rho), n_people=1000, k=1, n_runs=200)
        rows.append(
            {
                "rho": rho,
                "r_mean": mc.r_inf.mean(),
                "r_sd": mc.r_inf.std(ddof=1),
                "s_mean": mc.s_max.mean(),
                "s_sd": mc.s_max.std(ddof=1),
                "r_formula": r_inf_limit(rho),
                "s_formula": s_max_limit(rho),
            }
        )
    mc_frame = pd.DataFrame(rows)
    _write(curve, "e3_formulas")
    _write(mc_frame, "e3_monte_carlo")
    _save(plot_rho_dependence(curve, mc_frame), "e3_rho_dependence")
    return {
        "r_inf_rho1": r_inf_limit(1.0),
        "s_max_rho1": s_max_limit(1.0),
        "dr_inf_drho_rho1": dr_inf_drho(1.0),
        "ds_max_drho_rho1": ds_max_drho(1.0),
        "max_abs_diff_r": float(
            (mc_frame["r_mean"] - mc_frame["r_formula"]).abs().max()
        ),
        "max_abs_diff_s": float(
            (mc_frame["s_mean"] - mc_frame["s_formula"]).abs().max()
        ),
    }


def e4() -> dict[str, float]:
    """Gillespie trajectories over the ODE, and final size histograms MT vs DK."""
    run_frames, ode_frames = [], []
    for model, t_plot in (("MT", 20.0), ("DK", 10.0)):
        params = ModelParams(model, beta=2.0, alpha=1.0)
        mc = run_monte_carlo(  # fixed s0 = 20 / 2000 = 0.01
            params, n_people=2000, k=20, n_runs=30, seed=SEED, n_grid=401
        )
        keep = mc.t <= t_plot
        ode = solve_ode(params, s0=0.01, n_points=20_001)
        ode_frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "t": mc.t[keep],
                    "I": np.interp(mc.t[keep], ode.t, ode.i_frac),
                    "S": np.interp(mc.t[keep], ode.t, ode.s_frac),
                    "R": np.interp(mc.t[keep], ode.t, ode.r_frac),
                }
            )
        )
        run_frames.append(_trajectory_frame(mc, model, keep))
    runs, ode_curves = pd.concat(run_frames), pd.concat(ode_frames)
    _write(runs, "e4_trajectories")
    _write(ode_curves, "e4_ode")
    _save(plot_trajectories_vs_ode(runs, ode_curves), "e4_trajectories")
    exact = r_inf_limit(1.0)
    sizes = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": model,
                    "heard": _batch(
                        ModelParams(model, beta=1.0, alpha=1.0),
                        n_people=1000,
                        k=1,
                        n_runs=1000,
                    ).r_inf,
                }
            )
            for model in ("MT", "DK")
        ]
    )
    _write(sizes, "e4_final_size")
    _save(plot_final_size_hist(sizes, exact), "e4_final_size_hist")
    numbers = {"r_inf_formula": exact}
    for model, part in sizes.groupby("model"):
        major = part["heard"] > MAJOR * exact
        numbers[f"early_extinct_{model}"] = float((~major).sum())
        numbers[f"mean_heard_major_{model}"] = float(part.loc[major, "heard"].mean())
        numbers[f"sd_heard_major_{model}"] = float(part.loc[major, "heard"].std(ddof=1))
        numbers[f"sd_heard_all_{model}"] = float(part["heard"].std(ddof=1))
    return numbers


def e5() -> dict[str, float]:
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
    _write(data, "e5_convergence")
    _save(plot_convergence(data, slope), "e5_convergence")
    return {"loglog_slope": slope}


def e6() -> dict[str, float]:
    """From one spreader: spread of major outbreaks ~ N^-1/2, early extinction ~ 1/N."""
    exact = r_inf_limit(1.0)
    rows = []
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
                }
            )
    data = pd.DataFrame(rows)
    _write(data, "e6_clt")
    _save(plot_clt(data), "e6_clt")
    at = data[data["N"] == 1000].set_index("model")
    return {
        "sd_sqrt_n_MT_N1000": float(at.loc["MT", "sd_sqrt_n"]),
        "sd_sqrt_n_DK_N1000": float(at.loc["DK", "sd_sqrt_n"]),
        "early_times_n_DK_N100": float(
            data[(data["model"] == "DK") & (data["N"] == 100)]["early_times_n"].iloc[0]
        ),
        "early_MT_total": float(data[data["model"] == "MT"]["early"].sum()),
    }


def e7() -> dict[str, float]:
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
    _write(ext, "e7_extinction")
    _write(pd.DataFrame({"heard": two_modes}), "e7_two_modes")
    _save(plot_forgetting(ext, two_modes, (rho_axis, d_axis, size)), "e7_forgetting")
    deviation = (ext["p_ext"] - ext["delta_over_beta"]).abs() / ext["se"]
    return {
        "max_deviation_in_se": float(deviation.max()),
        "share_between_modes": float(((two_modes > 0.05) & (two_modes < 0.3)).mean()),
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
    _write(curve, "e8_formulas")
    _write(mc_frame, "e8_monte_carlo")
    _save(plot_prebunk(curve, mc_frame), "e8_prebunk")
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
    beta, factor, s0 = 3.0, 4.0, 0.001
    rows = []
    for delta in (0.0, 0.5):
        for label, lever in (
            (rf"$\alpha \times {factor:g}$, $\delta = {delta:g}$", (beta, factor)),
            (rf"$\beta / {factor:g}$, $\delta = {delta:g}$", (beta / factor, 1.0)),
        ):
            for t_c in np.linspace(0.0, 12.0, 49):
                res = solve_ode(
                    _mt(beta, delta), s0=s0, intervention=Intervention(t_c, *lever)
                )
                rows.append(
                    {"label": label, "delta": delta, "t_c": t_c, "heard": res.r_inf}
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
    _write(curves, "e9_curves")
    _write(mc_frame, "e9_monte_carlo")
    _save(plot_intervention(curves, mc_frame, base.t_peak), "e9_intervention")

    def at(delta: float, lever: str, t_c: float) -> float:
        part = curves[
            (curves["delta"] == delta) & curves["label"].str.startswith(lever)
        ]
        return float(part.loc[(part["t_c"] - t_c).abs().idxmin(), "heard"])

    return {
        "heard_no_intervention": base.r_inf,
        "t_peak": base.t_peak,
        "heard_alpha_tc2": at(0.0, r"$\alpha", 2.0),
        "heard_beta_tc2": at(0.0, r"$\beta", 2.0),
        "heard_alpha_tc2_delta0.5": at(0.5, r"$\alpha", 2.0),
        "heard_beta_tc2_delta0.5": at(0.5, r"$\beta", 2.0),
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
    columns = ["experiment", "name", "value"]
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    numbers = pd.concat([old[~old["experiment"].isin(chosen)], pd.DataFrame(rows)])
    _write(numbers.sort_values(["experiment", "name"]), "key_numbers")
    return numbers
