import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit, s_max_limit
from rumor_spreading_models.analysis.invariants import first_integral
from rumor_spreading_models.models.params import ModelParams
from rumor_spreading_models.simulation.ode import S_STOP, solve_ode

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
