import numpy as np
import pytest

from rumor_spreading_models.models import Intervention, ModelParams
from rumor_spreading_models.simulation.ode import solve_ode


def make(model: str = "MT", **kw: float) -> ModelParams:
    return ModelParams(
        model, **{"N": 10_000, "beta": 2.0, "alpha": 1.0, "k": 100, **kw}
    )


def test_fractions_sum_to_one() -> None:
    result = solve_ode(make(delta=0.3, p=0.1), t_max=200.0)
    assert result.y.sum(axis=0) == pytest.approx(1.0, abs=1e-9)


def test_fractions_stay_non_negative() -> None:
    result = solve_ode(make(), t_max=200.0)
    assert result.y.min() >= -1e-12


def test_stops_when_spreaders_vanish() -> None:
    result = solve_ode(make(), t_max=200.0)
    assert result.settled
    assert result.y[1, -1] == pytest.approx(1e-10, rel=1e-6)


def test_short_t_max_is_reported_not_hidden() -> None:
    assert not solve_ode(make(), t_max=1.0).settled


def test_dk_at_t_equals_mt_at_2t() -> None:
    mt = solve_ode(make("MT"), t_max=200.0, n_points=20_001)
    dk = solve_ode(make("DK"), t_max=200.0, n_points=20_001)
    mt_at_2t = [np.interp(2 * dk.t, mt.t, row) for row in mt.y]
    assert dk.y == pytest.approx(np.array(mt_at_2t), abs=1e-5)


def test_early_intervention_reduces_final_size() -> None:
    params = make(beta=3.0)
    base = solve_ode(params, t_max=200.0)
    early = solve_ode(params, t_max=200.0, intervention=Intervention(2.0, 3.0, 4.0))
    assert early.y[2, -1] < base.y[2, -1] - 0.1


def test_late_intervention_changes_little() -> None:
    params = make(beta=3.0)
    base = solve_ode(params, t_max=200.0)
    late = solve_ode(params, t_max=200.0, intervention=Intervention(8.0, 3.0, 4.0))
    assert late.y[2, -1] == pytest.approx(base.y[2, -1], abs=0.05)


@pytest.mark.parametrize("kw", [{"t_max": 0.0}, {"t_max": -1.0}])
def test_invalid_t_max_raises(kw: dict) -> None:
    with pytest.raises(ValueError):
        solve_ode(make(), **kw)


def test_s0_below_extinction_threshold_raises() -> None:
    with pytest.raises(ValueError):
        solve_ode(ModelParams("MT", N=10**12, beta=1.0), t_max=10.0)
