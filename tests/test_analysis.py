import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import (
    final_ignorants,
    final_size,
    kappa,
    prebunk_threshold,
    s_max,
)
from rumor_spreading_models.analysis.invariants import first_integral_drift
from rumor_spreading_models.analysis.sensitivity import (
    dr_inf_drho,
    ds_max_drho,
    one_at_a_time,
    sobol_indices,
)
from rumor_spreading_models.analysis.stability import (
    equilibrium_eigenvalues,
    jacobian,
    reduced_rhs,
)
from rumor_spreading_models.models import Intervention, ModelParams, rhs
from rumor_spreading_models.simulation.ode import solve_ode

# (model, beta, delta) with alpha = 1; every case keeps kappa > 1
CASES = [
    ("MT", 1.0, 0.0),
    ("MT", 3.0, 0.0),
    ("MT", 2.0, 0.5),
    ("DK", 2.0, 0.0),
    ("DK", 3.0, 1.0),
]


def make(model: str, beta: float, delta: float, **kw: float) -> ModelParams:
    return ModelParams(model, N=10_000, beta=beta, alpha=1.0, k=100, delta=delta, **kw)


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_first_integral_is_constant(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    result = solve_ode(params, t_max=300.0, n_points=5001)
    drift = first_integral_drift(
        params.rho, params.delta_ratio, result.y[0], result.y[1]
    )
    assert drift < 1e-8


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_final_ignorants_matches_ode(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    result = solve_ode(params, t_max=300.0)
    exact = final_ignorants(params.rho, params.delta_ratio, 1 - params.s0, params.s0)
    assert result.settled
    assert result.y[0, -1] == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("rho", [0.5, 1.0, 3.0])
def test_final_size_solves_classical_equation(rho: float) -> None:
    # s0 -> 0: R = 1 - exp(-(1+rho) R), mathematical_foundation.md
    r_inf = final_size(rho, 0.0, 1e-12)
    assert r_inf == pytest.approx(1 - np.exp(-(1 + rho) * r_inf), abs=1e-9)


def test_final_size_rho_one_is_classical_value() -> None:
    assert final_size(1.0, 0.0, 1e-12) == pytest.approx(0.7968121, abs=1e-6)


def test_final_ignorants_without_spreaders_is_unchanged() -> None:
    assert final_ignorants(2.0, 0.0, 0.7, 0.0) == 0.7


@pytest.mark.parametrize(("model", "beta", "delta"), CASES)
def test_s_max_matches_ode(model: str, beta: float, delta: float) -> None:
    params = make(model, beta, delta)
    result = solve_ode(params, t_max=300.0, n_points=20_001)
    exact = s_max(params.rho, params.delta_ratio, 1 - params.s0, params.s0)
    assert result.y[1].max() == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("rho", [0.5, 1.0, 3.0])
def test_s_max_classical_closed_form(rho: float) -> None:
    assert s_max(rho, 0.0, 1.0, 0.0) == pytest.approx(1 - np.log(1 + rho) / rho)


def test_s_max_is_s0_when_rumor_cannot_grow() -> None:
    params = make("MT", 1.0, 0.0, p=0.6)  # I(0) = 0.39 < 1/kappa = 0.5
    result = solve_ode(params, t_max=300.0)
    exact = s_max(params.rho, 0.0, 1 - params.s0 - params.p, params.s0)
    assert exact == params.s0
    assert result.y[1].max() == pytest.approx(params.s0, abs=1e-12)


def test_prebunk_threshold_values() -> None:
    assert prebunk_threshold(3.0, 0.0) == pytest.approx(0.75)
    assert prebunk_threshold(3.0, 1.0) == pytest.approx(0.5)
    assert prebunk_threshold(1.0, 2.0) == 0.0  # kappa < 1: no growth even for p = 0


@pytest.mark.parametrize(("p", "grows"), [(0.5, True), (0.8, False)])
def test_prebunk_threshold_separates_growth_from_decay(p: float, grows: bool) -> None:
    params = make("MT", 3.0, 0.0, p=p)  # p* = 0.75
    result = solve_ode(params, t_max=300.0)
    assert bool(result.y[1].max() > params.s0 * 1.5) is grows


def test_final_ignorants_after_intervention_uses_state_at_t_c() -> None:
    params = make("MT", 3.0, 0.5)
    t_c, new_beta, new_alpha = 2.0, 3.0, 4.0
    at_t_c = solve_ode(params, t_max=t_c).y[:, -1]
    after = Intervention(t_c, new_beta, new_alpha)
    result = solve_ode(params, t_max=300.0, intervention=after)
    rho_new, d_new = new_beta / new_alpha, params.delta / new_alpha
    exact = final_ignorants(rho_new, d_new, at_t_c[0], at_t_c[1])
    assert result.settled
    assert result.y[0, -1] == pytest.approx(exact, abs=1e-8)


def test_reduced_rhs_matches_full_mt_rhs() -> None:
    params = make("MT", 2.0, 0.3)
    i, s = 0.6, 0.15
    full = rhs(params, (i, s, 1 - i - s))
    assert reduced_rhs(params.rho, params.delta_ratio, i, s) == pytest.approx(full[:2])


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
    numeric = (s_max(rho + h, 0.0, 1.0, 0.0) - s_max(rho - h, 0.0, 1.0, 0.0)) / (2 * h)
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
