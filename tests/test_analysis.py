import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit, s_max_limit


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
