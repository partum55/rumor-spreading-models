import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit, s_max_limit
from rumor_spreading_models.analysis.sensitivity import (
    dr_inf_drho,
    ds_max_drho,
    final_size_by_n,
    oat_ode,
    sweep_rho,
)
from rumor_spreading_models.models.params import ModelParams


@pytest.mark.parametrize("rho", [0.01, 1.0, 100.0])
def test_r_inf_solves_final_size_equation(rho: float) -> None:
    r_inf = r_inf_limit(rho)
    assert r_inf == pytest.approx(1 - np.exp(-(1 + rho) * r_inf), abs=1e-12)


def test_r_inf_mt_classic_value() -> None:
    # 20.3% never hear the rumor for rho = 1 (sudbury1985proportion)
    assert 1 - r_inf_limit(1.0) == pytest.approx(0.203, abs=5e-4)


def test_s_max_at_rho_one() -> None:
    assert s_max_limit(1.0) == pytest.approx(1 - np.log(2))


@pytest.mark.parametrize("func", [r_inf_limit, s_max_limit])
def test_limits_reject_non_positive_rho(func: object) -> None:
    with pytest.raises(ValueError):
        func(0.0)


# --- sensitivity ---

RHOS = [0.1, 1.0, 5.0]


def _central_diff(func: object, rho: float, h: float = 1e-5) -> float:
    return (func(rho + h) - func(rho - h)) / (2 * h)


@pytest.mark.parametrize("rho", RHOS)
def test_dr_inf_drho_matches_finite_difference(rho: float) -> None:
    assert dr_inf_drho(rho) == pytest.approx(_central_diff(r_inf_limit, rho), rel=1e-5)


@pytest.mark.parametrize("rho", RHOS)
def test_ds_max_drho_matches_finite_difference(rho: float) -> None:
    assert ds_max_drho(rho) == pytest.approx(_central_diff(s_max_limit, rho), rel=1e-5)


def test_limits_grow_with_rho() -> None:
    sweep = sweep_rho(np.linspace(0.05, 20, 200))
    assert (sweep.dr_inf_drho > 0).all() and (sweep.ds_max_drho > 0).all()


def test_elasticity_is_relative_derivative() -> None:
    sweep = sweep_rho(np.array(RHOS))
    expected = sweep.rho * sweep.dr_inf_drho / sweep.r_inf
    np.testing.assert_allclose(sweep.r_inf_elasticity, expected)


def test_scaling_beta_or_alpha_with_same_rho_gives_same_final_size() -> None:
    # beta / f and alpha * f give the same rho = beta / (alpha f)
    base = ModelParams("MT", beta=1.0, alpha=1.0)
    factors = np.array([0.5, 2.0, 4.0])
    by_alpha = oat_ode(base, s0=0.01, name="alpha", factors=factors)
    by_beta = oat_ode(base, s0=0.01, name="beta", factors=1 / factors)
    np.testing.assert_allclose(by_alpha.r_inf, by_beta.r_inf, atol=1e-9)


def test_alpha_also_sets_the_time_scale() -> None:
    # same rho, but alpha * f runs f times faster: tau = alpha t
    base = ModelParams("MT", beta=1.0, alpha=1.0)
    factors = np.array([0.5, 2.0, 4.0])
    by_alpha = oat_ode(base, s0=0.01, name="alpha", factors=factors)
    by_beta = oat_ode(base, s0=0.01, name="beta", factors=1 / factors)
    np.testing.assert_allclose(by_alpha.t_peak * factors, by_beta.t_peak, rtol=1e-8)


def test_oat_scales_s0() -> None:
    base = ModelParams("MT", beta=1.0, alpha=1.0)
    res = oat_ode(base, s0=0.01, name="s0", factors=np.array([0.1, 1.0]))
    np.testing.assert_allclose(res.values, [0.001, 0.01])


def test_oat_rejects_unknown_parameter() -> None:
    base = ModelParams("MT", beta=1.0, alpha=1.0)
    with pytest.raises(ValueError):
        oat_ode(base, s0=0.01, name="gamma", factors=np.array([1.0]))


def test_final_size_spread_shrinks_with_n() -> None:
    # 25 times more people: std should drop about 5 times (1/sqrt(N))
    params = ModelParams("MT", beta=1.0, alpha=1.0)
    res = final_size_by_n(params, n_people=[200, 5_000], n_runs=40, seed=0)
    assert res.std[1] < res.std[0] / 2.5
