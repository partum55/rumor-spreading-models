import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import final_size, kappa, s_max_limit
from rumor_spreading_models.analysis.global_sensitivity import (
    one_at_a_time,
    sobol_indices,
)
from rumor_spreading_models.analysis.sensitivity import dr_inf_drho, ds_max_drho
from rumor_spreading_models.analysis.stability import (
    equilibrium_eigenvalues,
    jacobian,
    reduced_rhs,
)
from rumor_spreading_models.models.maki_thompson import rhs_mt


def test_reduced_rhs_matches_full_mt_rhs() -> None:
    rho, d, i, s = 2.0, 0.3, 0.6, 0.15
    full = rhs_mt(0.0, np.array([i, s, 1 - i - s]), rho, 1.0, d)
    assert reduced_rhs(rho, d, i, s) == pytest.approx(full[:2])


def test_jacobian_matches_finite_differences() -> None:
    rho, d, i, s, h = 2.0, 0.3, 0.6, 0.15, 1e-6
    numeric = np.column_stack(
        [
            (reduced_rhs(rho, d, i + h, s) - reduced_rhs(rho, d, i - h, s)) / (2 * h),
            (reduced_rhs(rho, d, i, s + h) - reduced_rhs(rho, d, i, s - h)) / (2 * h),
        ]
    )
    assert jacobian(rho, d, i, s) == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("i_star", [0.2, 0.5, 0.9])
def test_equilibrium_eigenvalues_match_jacobian(i_star: float) -> None:
    rho, d = 2.0, 0.3
    expected = sorted(np.linalg.eigvals(jacobian(rho, d, i_star, 0.0)).real)
    assert sorted(equilibrium_eigenvalues(rho, d, i_star)) == pytest.approx(expected)


def test_equilibrium_is_transversally_stable_below_one_over_kappa() -> None:
    rho, d = 2.0, 0.3
    threshold = 1 / kappa(rho, d)
    assert equilibrium_eigenvalues(rho, d, threshold - 0.01)[1] < 0
    assert equilibrium_eigenvalues(rho, d, threshold + 0.01)[1] > 0


def test_dr_inf_drho_matches_finite_difference() -> None:
    rho, h = 1.5, 1e-5
    numeric = (final_size(rho + h, 0.0, 1e-12) - final_size(rho - h, 0.0, 1e-12)) / (
        2 * h
    )
    assert dr_inf_drho(rho) == pytest.approx(numeric, rel=1e-5)


def test_ds_max_drho_matches_finite_difference() -> None:
    rho, h = 1.5, 1e-6
    numeric = (s_max_limit(rho + h) - s_max_limit(rho - h)) / (2 * h)
    assert ds_max_drho(rho) == pytest.approx(numeric, rel=1e-6)


def ishigami(x: np.ndarray) -> np.ndarray:
    return (
        np.sin(x[:, 0])
        + 7 * np.sin(x[:, 1]) ** 2
        + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])
    )


def test_sobol_indices_match_ishigami_reference() -> None:
    bounds = np.array([[-np.pi, np.pi]] * 3)
    first, total = sobol_indices(ishigami, bounds, n_base=2**14, seed=0)
    assert first == pytest.approx([0.3139, 0.4424, 0.0], abs=0.03)
    assert total == pytest.approx([0.5576, 0.4424, 0.2437], abs=0.03)


def test_one_at_a_time_varies_one_parameter() -> None:
    bounds = np.array([[0.0, 1.0], [10.0, 20.0]])
    base = np.array([0.5, 15.0])
    out = one_at_a_time(lambda x: x[:, 0] + 100 * x[:, 1], bounds, base)
    assert out.tolist() == [[1500.0, 1501.0], [1000.5, 2000.5]]
