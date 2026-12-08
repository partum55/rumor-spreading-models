"""Closed forms (forgetting, prebunking, changed state) checked against the ODE."""

import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import (
    final_ignorants,
    final_size,
    prebunk_threshold,
    r_inf_limit,
    s_max_from_state,
    s_max_limit,
)
from rumor_spreading_models.analysis.invariants import first_integral_drift
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.ode import solve_ode

S0 = 0.01
# (model, beta, delta) with alpha = 1; every case keeps kappa > 1
CASES = [
    ("MT", 1.0, 0.0),
    ("MT", 3.0, 0.0),
    ("MT", 2.0, 0.5),
    ("DK", 2.0, 0.0),
    ("DK", 3.0, 1.0),
]


def make(model: str, beta: float, delta: float) -> ModelParams:
    return ModelParams(model, beta=beta, alpha=1.0, delta=delta)


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_first_integral_is_constant(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    res = solve_ode(params, s0=S0, n_points=5001)
    drift = first_integral_drift(res.i_frac, res.s_frac, params.rho, params.delta_ratio)
    assert drift < 1e-8


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_final_ignorants_matches_ode(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    res = solve_ode(params, s0=S0)
    exact = final_ignorants(params.rho, params.delta_ratio, 1 - S0, S0)
    assert res.i_frac[-1] == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("rho", [0.5, 1.0, 3.0])
def test_final_size_agrees_with_the_classical_root(rho: float) -> None:
    # s0 -> 0 and no forgetting must reduce to R = 1 - exp(-(1+rho) R)
    assert final_size(rho, 0.0, 1e-12) == pytest.approx(r_inf_limit(rho), abs=1e-9)


def test_final_ignorants_without_spreaders_is_unchanged() -> None:
    assert final_ignorants(2.0, 0.0, 0.7, 0.0) == 0.7


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_s_max_from_state_matches_ode(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    res = solve_ode(params, s0=S0)
    exact = s_max_from_state(params.rho, params.delta_ratio, 1 - S0, S0)
    assert res.s_max == pytest.approx(exact, abs=1e-7)


@pytest.mark.parametrize("rho", [0.5, 1.0, 3.0])
def test_s_max_from_state_reduces_to_the_classical_limit(rho: float) -> None:
    assert s_max_from_state(rho, 0.0, 1.0, 0.0) == pytest.approx(s_max_limit(rho))


def test_s_max_is_s0_when_the_rumor_cannot_grow() -> None:
    res = solve_ode(make("MT", 1.0, 0.0), s0=S0, p=0.6)  # I(0) = 0.39 < 1/kappa = 0.5
    assert s_max_from_state(1.0, 0.0, 1 - S0 - 0.6, S0) == S0
    assert (res.s_max, res.t_peak) == (S0, 0.0)


def test_prebunk_threshold_values() -> None:
    assert prebunk_threshold(3.0, 0.0) == pytest.approx(0.75)
    assert prebunk_threshold(3.0, 1.0) == pytest.approx(0.5)
    assert prebunk_threshold(1.0, 2.0) == 0.0  # kappa < 1: no growth even for p = 0


@pytest.mark.parametrize(("p", "grows"), [(0.5, True), (0.8, False)])
def test_prebunk_threshold_separates_growth_from_decay(p: float, grows: bool) -> None:
    res = solve_ode(make("MT", 3.0, 0.0), s0=S0, p=p)  # p* = 0.75
    assert (res.t_peak > 0) is grows


def test_final_size_with_prebunking_matches_ode() -> None:
    res = solve_ode(make("MT", 3.0, 0.0), s0=S0, p=0.3)
    assert res.r_inf == pytest.approx(final_size(3.0, 0.0, S0, 0.3), abs=1e-8)


def test_final_ignorants_after_intervention_uses_state_at_t_c() -> None:
    params = make("MT", 3.0, 0.5)
    t_c, new_beta, new_alpha = 2.0, 3.0, 4.0
    # before t_c the run equals the one without intervention, which is smooth,
    # so interpolating it gives the state at t_c (the switched run has a kink there)
    before = solve_ode(params, s0=S0, n_points=20_001)
    i_c = np.interp(t_c, before.t, before.i_frac)
    s_c = np.interp(t_c, before.t, before.s_frac)
    res = solve_ode(params, s0=S0, intervention=Intervention(t_c, new_beta, new_alpha))
    exact = final_ignorants(new_beta / new_alpha, params.delta / new_alpha, i_c, s_c)
    assert res.i_frac[-1] == pytest.approx(exact, abs=1e-6)


def test_intervention_levers_agree_without_forgetting() -> None:
    # without forgetting only rho' matters: beta/4 and alpha*4 give the same size
    base = make("MT", 3.0, 0.0)
    by_alpha = solve_ode(base, s0=S0, intervention=Intervention(2.0, 3.0, 4.0))
    by_beta = solve_ode(base, s0=S0, intervention=Intervention(2.0, 0.75, 1.0))
    assert by_alpha.r_inf == pytest.approx(by_beta.r_inf, abs=1e-8)


def test_intervention_levers_differ_with_forgetting() -> None:
    # kappa' = (alpha' + beta')/(alpha' + delta) depends on which rate moved
    base = make("MT", 3.0, 0.5)
    by_alpha = solve_ode(base, s0=S0, intervention=Intervention(2.0, 3.0, 4.0))
    by_beta = solve_ode(base, s0=S0, intervention=Intervention(2.0, 0.75, 1.0))
    assert abs(by_alpha.r_inf - by_beta.r_inf) > 0.01
