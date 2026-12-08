import numpy as np
import pytest

from rumor_spreading_models.models.daley_kendall import rhs_dk
from rumor_spreading_models.models.maki_thompson import rhs_mt
from rumor_spreading_models.models.params import ModelParams

STATE = np.array([0.6, 0.3, 0.1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "XX", "beta": 1.0, "alpha": 1.0},
        {"model": "MT", "beta": 0.0, "alpha": 1.0},
        {"model": "MT", "beta": 1.0, "alpha": -1.0},
        {"model": "MT", "beta": float("nan"), "alpha": 1.0},
    ],
)
def test_params_reject_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ModelParams(**kwargs)


def test_rho_is_beta_over_alpha() -> None:
    assert ModelParams("MT", beta=3.0, alpha=1.5).rho == 2.0


@pytest.mark.parametrize("rhs", [rhs_mt, rhs_dk])
def test_rates_sum_to_zero(rhs: object) -> None:
    assert sum(rhs(0.0, STATE, 2.0, 1.0)) == pytest.approx(0.0, abs=1e-15)


def test_dk_rates_are_twice_mt() -> None:
    np.testing.assert_allclose(
        rhs_dk(0.0, STATE, 2.0, 1.0), 2 * np.array(rhs_mt(0.0, STATE, 2.0, 1.0))
    )
