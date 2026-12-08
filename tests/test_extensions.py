"""Forgetting delta, prebunking p and intervention on top of the classical core."""

import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import final_size
from rumor_spreading_models.models.daley_kendall import rhs_dk
from rumor_spreading_models.models.maki_thompson import rhs_mt
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import run_monte_carlo
from rumor_spreading_models.simulation.ode import solve_ode
from rumor_spreading_models.simulation.stochastic import simulate

STATE = np.array([0.6, 0.3, 0.1])


def params(model: str = "MT", beta: float = 2.0, delta: float = 0.0) -> ModelParams:
    return ModelParams(model, beta=beta, alpha=1.0, delta=delta)


@pytest.mark.parametrize("rhs", [rhs_mt, rhs_dk])
def test_rates_with_forgetting_sum_to_zero(rhs: object) -> None:
    assert sum(rhs(0.0, STATE, 2.0, 1.0, 0.3)) == pytest.approx(0.0, abs=1e-15)


def test_dk_forgetting_is_not_doubled() -> None:
    with_delta = np.array(rhs_dk(0.0, STATE, 2.0, 1.0, 0.3))
    without = np.array(rhs_dk(0.0, STATE, 2.0, 1.0))
    np.testing.assert_allclose(with_delta - without, [0.0, -0.3 * 0.3, 0.3 * 0.3])


def test_delta_ratio_uses_pair_meeting_scale() -> None:
    assert params("MT", delta=0.4).delta_ratio == pytest.approx(0.4)
    assert params("DK", delta=0.4).delta_ratio == pytest.approx(0.2)


@pytest.mark.parametrize("delta", [-0.1, float("nan")])
def test_params_reject_invalid_delta(delta: float) -> None:
    with pytest.raises(ValueError):
        params(delta=delta)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"t_c": -1.0, "beta": 1.0, "alpha": 1.0},
        {"t_c": 1.0, "beta": 0.0, "alpha": 1.0},
        {"t_c": 1.0, "beta": 1.0, "alpha": float("nan")},
    ],
)
def test_intervention_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Intervention(**kwargs)


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_ode_with_forgetting_and_prebunking_conserves_population(model: str) -> None:
    res = solve_ode(params(model, delta=0.3), s0=0.01, p=0.1)
    np.testing.assert_allclose(res.i_frac + res.s_frac + res.r_frac, 1.0, atol=1e-9)


def test_ode_r_inf_excludes_prebunked() -> None:
    res = solve_ode(params(beta=3.0), s0=0.01, p=0.3)
    assert res.r_inf == pytest.approx(res.r_frac[-1] - 0.3)


@pytest.mark.parametrize(("s0", "p"), [(0.1, -0.1), (0.1, 1.0), (0.5, 0.6)])
def test_ode_rejects_invalid_prebunking(s0: float, p: float) -> None:
    with pytest.raises(ValueError):
        solve_ode(params(), s0=s0, p=p)


def test_early_intervention_lowers_final_size() -> None:
    base = solve_ode(params(beta=3.0), s0=0.01)
    early = solve_ode(
        params(beta=3.0), s0=0.01, intervention=Intervention(2.0, 3.0, 4.0)
    )
    assert early.r_inf < base.r_inf - 0.1


def test_late_intervention_changes_little() -> None:
    base = solve_ode(params(beta=3.0), s0=0.01)
    late = solve_ode(
        params(beta=3.0), s0=0.01, intervention=Intervention(8.0, 3.0, 4.0)
    )
    assert late.r_inf == pytest.approx(base.r_inf, abs=0.05)


def test_intervention_after_the_end_changes_nothing() -> None:
    base = solve_ode(params(beta=3.0), s0=0.01)
    after = solve_ode(
        params(beta=3.0), s0=0.01, intervention=Intervention(10 * base.t_end, 3.0, 4.0)
    )
    assert after.r_inf == base.r_inf


def test_intervention_at_time_zero_equals_new_rates_from_the_start() -> None:
    switched = solve_ode(
        params(beta=3.0), s0=0.01, intervention=Intervention(0.0, 1.0, 2.0)
    )
    direct = solve_ode(ModelParams("MT", beta=1.0, alpha=2.0), s0=0.01)
    assert switched.r_inf == pytest.approx(direct.r_inf, abs=1e-12)


def test_intervention_can_make_the_peak_sit_at_the_switch() -> None:
    # S still grows at t_c, then alpha jumps and I < 1/kappa', so the maximum is at t_c
    res = solve_ode(
        params(beta=3.0),
        s0=0.01,
        n_points=100_001,
        intervention=Intervention(1.5, 3.0, 40.0),
    )
    assert res.t_peak == pytest.approx(1.5)
    # the peak is a kink, so the grid maximum can only fall slightly below it
    assert res.s_frac.max() <= res.s_max <= res.s_frac.max() + 1e-3


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_ssa_with_forgetting_conserves_population(model: str) -> None:
    run = simulate(params(model, delta=0.3), n_people=200, k=3, seed=1, p=0.1)
    total = run.n_ignorants + run.n_spreaders + run.n_stiflers
    assert (total == 200).all()


def test_ssa_prebunked_start_as_stiflers_and_do_not_count_as_heard() -> None:
    run = simulate(params(beta=3.0), n_people=200, seed=2, p=0.5)
    assert run.n_stiflers[0] == 100
    assert run.r_inf == pytest.approx((run.n_stiflers[-1] - 100) / 200)


@pytest.mark.parametrize(
    ("n_people", "k", "p"), [(100, 1, -0.1), (100, 1, 1.0), (100, 60, 0.5)]
)
def test_ssa_rejects_invalid_prebunking(n_people: int, k: int, p: float) -> None:
    with pytest.raises(ValueError):
        simulate(params(), n_people=n_people, k=k, seed=0, p=p)


def test_ssa_same_seed_same_run_with_intervention() -> None:
    switch = Intervention(1.0, 2.0, 4.0)
    a = simulate(params(), n_people=200, seed=7, intervention=switch)
    b = simulate(params(), n_people=200, seed=7, intervention=switch)
    np.testing.assert_array_equal(a.n_spreaders, b.n_spreaders)


def test_ssa_intervention_after_the_end_changes_nothing() -> None:
    base = simulate(params(), n_people=200, seed=3)
    late = simulate(
        params(), n_people=200, seed=3, intervention=Intervention(1e6, 1.0, 9.0)
    )
    np.testing.assert_array_equal(base.n_stiflers, late.n_stiflers)


def test_no_early_extinction_without_forgetting() -> None:
    sizes = [
        simulate(params("MT", 1.0), n_people=500, seed=s).r_inf for s in range(300)
    ]
    assert min(sizes) > 0.05


def test_early_extinction_probability_is_delta_over_beta() -> None:
    # one spreader is a birth-death process: dies out with probability delta/beta
    forgetting = params("MT", beta=2.0, delta=0.5)
    sizes = [simulate(forgetting, n_people=500, seed=s).r_inf for s in range(600)]
    assert np.mean(np.array(sizes) < 0.05) == pytest.approx(0.25, abs=0.07)  # ~4 SE


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_mc_mean_final_size_matches_closed_form_with_forgetting(model: str) -> None:
    forgetting = params(model, beta=3.0, delta=0.5)
    mc = run_monte_carlo(forgetting, n_people=2000, k=20, n_runs=100, seed=1, n_grid=2)
    exact = final_size(forgetting.rho, forgetting.delta_ratio, 0.01)
    assert mc.r_inf.mean() == pytest.approx(exact, abs=0.005)


def test_mc_intervention_lowers_mean_final_size() -> None:
    base = run_monte_carlo(
        params(beta=3.0), n_people=1000, k=10, n_runs=40, seed=5, n_grid=2
    )
    cut = run_monte_carlo(
        params(beta=3.0),
        n_people=1000,
        k=10,
        n_runs=40,
        seed=5,
        n_grid=2,
        intervention=Intervention(1.0, 3.0, 4.0),
    )
    assert cut.r_inf.mean() < base.r_inf.mean() - 0.05
