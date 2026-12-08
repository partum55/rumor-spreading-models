import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit, s_max_limit
from rumor_spreading_models.analysis.invariants import first_integral
from rumor_spreading_models.models.params import ModelParams
from rumor_spreading_models.simulation.monte_carlo import (
    fractions_on_grid,
    run_monte_carlo,
)
from rumor_spreading_models.simulation.ode import S_STOP, solve_ode
from rumor_spreading_models.simulation.stochastic import RunResult, simulate

MT = ModelParams("MT", beta=1.0, alpha=1.0)
DK = ModelParams("DK", beta=1.0, alpha=1.0)


def test_ode_fractions_sum_to_one() -> None:
    res = solve_ode(MT, s0=0.01)
    np.testing.assert_allclose(res.i_frac + res.s_frac + res.r_frac, 1.0, atol=1e-9)


def test_ode_fractions_non_negative() -> None:
    res = solve_ode(MT, s0=0.01)
    assert min(res.i_frac.min(), res.s_frac.min(), res.r_frac.min()) >= -1e-12


def test_ode_conserves_first_integral() -> None:
    params = ModelParams("MT", beta=2.5, alpha=1.0)
    res = solve_ode(params, s0=0.01)
    h = first_integral(res.i_frac, res.s_frac, params.rho)
    np.testing.assert_allclose(h, h[0], atol=1e-8)


@pytest.mark.parametrize("rho", [0.5, 1.0, 4.0])
def test_ode_r_inf_matches_root(rho: float) -> None:
    res = solve_ode(ModelParams("MT", beta=rho, alpha=1.0), s0=1e-6)
    assert res.r_inf == pytest.approx(r_inf_limit(rho), abs=1e-5)


@pytest.mark.parametrize("rho", [0.5, 1.0, 4.0])
def test_ode_s_max_matches_formula(rho: float) -> None:
    res = solve_ode(ModelParams("MT", beta=rho, alpha=1.0), s0=1e-6)
    assert res.s_max == pytest.approx(s_max_limit(rho), abs=1e-5)


def test_ode_stops_when_spreaders_vanish() -> None:
    res = solve_ode(MT, s0=0.01)
    assert res.s_frac[-1] == pytest.approx(S_STOP, rel=1e-6)


def test_ode_without_growth_peaks_at_start() -> None:
    # I(0) = 0.1 < 1/(1 + rho) = 0.5, so S only decreases
    res = solve_ode(MT, s0=0.9)
    assert (res.t_peak, res.s_max) == (0.0, pytest.approx(0.9))


def test_dk_peaks_at_half_the_mt_time() -> None:
    # DK at t equals MT at 2t; the peak time is well conditioned, unlike t_end,
    # where S barely changes and a 1e-12 error in S shifts the time by ~1e-6
    mt = solve_ode(MT, s0=0.01)
    dk = solve_ode(DK, s0=0.01)
    assert dk.t_peak == pytest.approx(mt.t_peak / 2, rel=1e-8)


@pytest.mark.parametrize("field", ["s_max", "r_inf"])
def test_dk_and_mt_share_peak_and_final_size(field: str) -> None:
    mt = solve_ode(MT, s0=0.01)
    dk = solve_ode(DK, s0=0.01)
    assert getattr(dk, field) == pytest.approx(getattr(mt, field), abs=1e-9)


@pytest.mark.parametrize("s0", [0.0, 1e-12, 1.5])
def test_ode_rejects_invalid_s0(s0: float) -> None:
    with pytest.raises(ValueError):
        solve_ode(MT, s0=s0)


# --- Gillespie SSA ---

BOTH = [MT, DK]


@pytest.mark.parametrize("params", BOTH)
def test_ssa_conserves_population(params: ModelParams) -> None:
    run = simulate(params, n_people=500, seed=1)
    total = run.n_ignorants + run.n_spreaders + run.n_stiflers
    assert (total == 500).all()


@pytest.mark.parametrize("params", BOTH)
def test_ssa_counts_non_negative(params: ModelParams) -> None:
    run = simulate(params, n_people=500, seed=1)
    counts = np.stack([run.n_ignorants, run.n_spreaders, run.n_stiflers])
    assert (counts >= 0).all()


@pytest.mark.parametrize("params", BOTH)
def test_ssa_moves_only_forward(params: ModelParams) -> None:
    # I -> S -> R only: ignorants never grow, stiflers never shrink
    run = simulate(params, n_people=500, seed=1)
    assert (np.diff(run.n_ignorants) <= 0).all()
    assert (np.diff(run.n_stiflers) >= 0).all()


@pytest.mark.parametrize(("params", "allowed"), [(MT, {1, -1}), (DK, {1, -1, -2})])
def test_ssa_spreader_jumps_match_event_table(
    params: ModelParams, allowed: set[int]
) -> None:
    run = simulate(params, n_people=500, seed=1)
    assert set(np.diff(run.n_spreaders).tolist()) <= allowed


@pytest.mark.parametrize("params", BOTH)
def test_ssa_ends_without_spreaders(params: ModelParams) -> None:
    run = simulate(params, n_people=500, seed=1)
    assert run.n_spreaders[-1] == 0


@pytest.mark.parametrize("params", BOTH)
def test_ssa_first_event_is_transmission(params: ModelParams) -> None:
    # a lone spreader has nobody to stifle it, so the rumor cannot die at once
    run = simulate(params, n_people=500, k=1, seed=7)
    assert run.n_spreaders[1] == 2


def test_ssa_same_seed_same_run() -> None:
    first = simulate(MT, n_people=300, seed=42)
    second = simulate(MT, n_people=300, seed=42)
    np.testing.assert_array_equal(first.t, second.t)


def test_ssa_different_seed_different_run() -> None:
    first = simulate(MT, n_people=300, seed=42)
    second = simulate(MT, n_people=300, seed=43)
    assert not np.array_equal(first.n_spreaders, second.n_spreaders)


@pytest.mark.parametrize("params", BOTH)
def test_ssa_final_size_near_limit(params: ModelParams) -> None:
    # fluctuations of the final share are O(1/sqrt(N)) (sudbury1985proportion)
    run = simulate(params, n_people=20_000, k=1, seed=3)
    assert run.r_inf == pytest.approx(r_inf_limit(params.rho), abs=0.02)


@pytest.mark.parametrize("params", BOTH)
def test_ssa_peak_time_near_ode(params: ModelParams) -> None:
    # k proportional to N, so the ODE limit applies (kurtz1970solutions);
    # also checks the DK time scale, which is half of MT
    run = simulate(params, n_people=20_000, k=200, seed=5)
    ode = solve_ode(params, s0=200 / 20_000)
    assert run.t_peak == pytest.approx(ode.t_peak, rel=0.1)


@pytest.mark.parametrize(("n_people", "k"), [(1, 1), (10, 0), (10, 11)])
def test_ssa_rejects_invalid_sizes(n_people: int, k: int) -> None:
    with pytest.raises(ValueError):
        simulate(MT, n_people=n_people, k=k, seed=0)


# --- Monte Carlo ---


def test_grid_takes_last_state_before_each_point() -> None:
    # hand-made run: events at t = 1 and t = 3, N = 4
    run = RunResult(
        params=MT,
        n_people=4,
        k=1,
        seed=0,
        t=np.array([0.0, 1.0, 3.0]),
        n_ignorants=np.array([3, 2, 2]),
        n_spreaders=np.array([1, 2, 1]),
        n_stiflers=np.array([0, 0, 1]),
        r_inf=0.25,
        s_max=0.5,
        t_peak=1.0,
        t_end=3.0,
    )
    grid = np.array([0.0, 0.5, 1.0, 2.9, 3.0, 10.0])
    spreaders = fractions_on_grid(run, grid)[1] * 4
    np.testing.assert_array_equal(spreaders, [1, 1, 2, 2, 1, 1])


def test_mc_same_seed_same_batch() -> None:
    first = run_monte_carlo(MT, n_people=300, n_runs=5, seed=10)
    second = run_monte_carlo(MT, n_people=300, n_runs=5, seed=10)
    np.testing.assert_array_equal(first.fractions, second.fractions)


def test_mc_runs_differ() -> None:
    batch = run_monte_carlo(MT, n_people=300, n_runs=5, seed=10)
    assert np.unique(batch.r_inf).size > 1


def test_mc_fractions_sum_to_one() -> None:
    batch = run_monte_carlo(DK, n_people=300, n_runs=5, seed=10)
    np.testing.assert_allclose(batch.fractions.sum(axis=1), 1.0)


@pytest.mark.parametrize("params", BOTH)
def test_mc_mean_close_to_ode(params: ModelParams) -> None:
    # k grows with N, so the mean follows the ODE (kurtz1970solutions)
    batch = run_monte_carlo(params, n_people=5_000, k=50, n_runs=20, seed=0)
    ode = solve_ode(params, s0=50 / 5_000)
    ode_s = np.interp(batch.t, ode.t, ode.s_frac)
    np.testing.assert_allclose(batch.mean[1], ode_s, atol=0.02)


def test_mc_mean_final_size_near_limit() -> None:
    batch = run_monte_carlo(MT, n_people=5_000, k=1, n_runs=50, seed=0)
    assert batch.r_inf.mean() == pytest.approx(r_inf_limit(1.0), abs=0.01)


@pytest.mark.parametrize(("n_runs", "n_grid"), [(0, 100), (5, 1)])
def test_mc_rejects_invalid_sizes(n_runs: int, n_grid: int) -> None:
    with pytest.raises(ValueError):
        run_monte_carlo(MT, n_people=100, n_runs=n_runs, seed=0, n_grid=n_grid)
