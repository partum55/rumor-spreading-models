import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import final_size
from rumor_spreading_models.models import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import (
    on_grid,
    run_many,
    sample_trajectories,
)
from rumor_spreading_models.simulation.ode import solve_ode
from rumor_spreading_models.simulation.stochastic import RunResult, gillespie


def run(params: ModelParams, seed: int = 0, **kw: bool) -> RunResult:
    return gillespie(params, rng=np.random.default_rng(seed), **kw)


@pytest.mark.parametrize("model", ["MT", "DK"])
@pytest.mark.parametrize("seed", range(5))
def test_counts_sum_to_n(model: str, seed: int) -> None:
    params = ModelParams(model, N=200, beta=2.0, k=3, delta=0.3, p=0.1)
    assert (run(params, seed).n.sum(axis=0) == params.N).all()


@pytest.mark.parametrize("model", ["MT", "DK"])
@pytest.mark.parametrize("seed", range(5))
def test_counts_stay_non_negative(model: str, seed: int) -> None:
    params = ModelParams(model, N=200, beta=2.0, k=3, delta=0.3, p=0.1)
    assert run(params, seed).n.min() >= 0


def test_run_ends_with_no_spreaders_and_time_increases() -> None:
    result = run(ModelParams("MT", N=200, beta=2.0))
    assert result.n[1, -1] == 0
    assert (np.diff(result.t) > 0).all()


@pytest.mark.parametrize("model", ["MT", "DK"])
@pytest.mark.parametrize("seed", range(10))
def test_first_event_is_transmission(model: str, seed: int) -> None:
    params = ModelParams(model, N=200, beta=2.0)
    assert run(params, seed).n[:, 1].tolist() == [params.N - 2, 2, 0]


def test_dk_has_events_removing_two_spreaders() -> None:
    result = run(ModelParams("DK", N=200, beta=2.0))
    assert (np.diff(result.n[1]) == -2).any()


def test_mt_never_removes_two_spreaders() -> None:
    result = run(ModelParams("MT", N=200, beta=2.0))
    assert (np.diff(result.n[1]) >= -1).all()


def test_same_seed_gives_same_run() -> None:
    params = ModelParams("MT", N=200, beta=2.0)
    assert np.array_equal(run(params, 7).n, run(params, 7).n)


def test_record_false_keeps_first_and_last_state() -> None:
    params = ModelParams("MT", N=200, beta=2.0)
    full, short = run(params, 3), run(params, 3, record=False)
    assert short.n.shape == (3, 2)
    assert np.array_equal(short.n[:, -1], full.n[:, -1])


def test_prebunked_do_not_count_as_heard() -> None:
    result = run(ModelParams("MT", N=200, beta=2.0, p=0.5))
    assert result.heard == pytest.approx(result.r_inf - 0.5)


def test_on_grid_takes_last_state_before_each_point() -> None:
    params = ModelParams("MT", N=10, beta=1.0)
    n = np.array([[9, 8, 8], [1, 2, 0], [0, 0, 2]])
    result = RunResult(params, None, np.array([0.0, 1.0, 2.0]), n, 0.2, 1.0)
    grid = np.array([0.0, 0.5, 1.0, 5.0])
    assert on_grid(result, grid)[1].tolist() == [0.1, 0.1, 0.2, 0.0]


def test_run_many_columns_seed_and_reproducibility() -> None:
    params = ModelParams("MT", N=100, beta=2.0)
    df = run_many(params, n_runs=5, seed=11)
    assert len(df) == 5
    assert (df["seed"] == 11).all()
    assert df.equals(run_many(params, n_runs=5, seed=11))


def test_no_early_extinction_without_forgetting() -> None:
    df = run_many(ModelParams("MT", N=500, beta=1.0), n_runs=300, seed=1)
    assert not df["early"].any()


def test_early_extinction_probability_with_forgetting() -> None:
    # one spreader is a birth-death process: dies out with probability delta/beta
    params = ModelParams("MT", N=500, beta=2.0, delta=0.5)
    df = run_many(params, n_runs=600, seed=3)
    assert df["early"].mean() == pytest.approx(0.25, abs=0.07)  # ~4 standard errors


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_mean_final_size_matches_ode(model: str) -> None:
    params = ModelParams(model, N=2000, beta=2.0, k=20)
    df = run_many(params, n_runs=200, seed=1)
    exact = final_size(params.rho, params.delta_ratio, params.s0)
    assert df["heard"].mean() == pytest.approx(exact, abs=0.005)


@pytest.mark.parametrize(("model", "t_end"), [("MT", 20.0), ("DK", 10.0)])
def test_mean_trajectory_matches_ode_at_fixed_spreader_fraction(
    model: str, t_end: float
) -> None:
    # fixed s0 = k/N, so the random start time does not blur the mean
    params = ModelParams(model, N=5000, beta=2.0, k=100)
    grid = np.linspace(0, t_end, 201)
    mean = sample_trajectories(params, n_runs=100, seed=2, grid=grid).mean(axis=0)
    ode = solve_ode(params, t_max=200.0, n_points=20_001)
    exact = np.array([np.interp(grid, ode.t, row) for row in ode.y])
    assert mean == pytest.approx(exact, abs=0.01)


def test_early_intervention_lowers_mean_final_size() -> None:
    params = ModelParams("MT", N=1000, beta=3.0, k=10)
    early = Intervention(1.0, 3.0, 4.0)
    base = run_many(params, n_runs=50, seed=5)["heard"].mean()
    cut = run_many(params, n_runs=50, seed=5, intervention=early)["heard"].mean()
    assert cut < base - 0.05
