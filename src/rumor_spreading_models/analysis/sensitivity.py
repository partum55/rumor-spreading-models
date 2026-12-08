"""Sensitivity of R_inf, S_max and timing to the model parameters.

Local (derivative-based) and one-at-a-time (OAT) analysis, saltelli2008global.
Mean-field R_inf and S_max depend on beta and alpha only through rho = beta / alpha,
so a global method over (beta, alpha) would add nothing beyond the rho sweep.
"""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from rumor_spreading_models.analysis.equilibria import r_inf_limit, s_max_limit
from rumor_spreading_models.models.params import ModelParams
from rumor_spreading_models.simulation.monte_carlo import run_monte_carlo
from rumor_spreading_models.simulation.ode import solve_ode


@dataclass(frozen=True)
class RhoSweep:
    """Limits for s0 -> 0 and their sensitivity on a grid of rho."""

    rho: np.ndarray  # (n_rho,)
    r_inf: np.ndarray  # (n_rho,)
    s_max: np.ndarray  # (n_rho,)
    dr_inf_drho: np.ndarray  # (n_rho,)
    ds_max_drho: np.ndarray  # (n_rho,)
    # % change of the output per 1 % change of rho; equals the elasticity in beta,
    # and minus the elasticity in alpha, because rho = beta / alpha
    r_inf_elasticity: np.ndarray  # (n_rho,)
    s_max_elasticity: np.ndarray  # (n_rho,)


@dataclass(frozen=True)
class OatResult:
    """ODE outputs when one parameter is scaled and the others stay at baseline."""

    name: str
    values: np.ndarray  # (n_values,) the scaled parameter
    r_inf: np.ndarray  # (n_values,)
    s_max: np.ndarray  # (n_values,)
    t_peak: np.ndarray  # (n_values,)


@dataclass(frozen=True)
class FinalSizeByN:
    """Monte Carlo mean and spread of the final share for several population sizes."""

    n_people: np.ndarray  # (n_sizes,)
    mean: np.ndarray  # (n_sizes,)
    std: np.ndarray  # (n_sizes,)


def dr_inf_drho(rho: float) -> float:
    """dR_inf/drho by the implicit function theorem.

    F(R, rho) = R - 1 + e^{-(1+rho)R} = 0 defines R_inf (equilibria.py).

    dF/dR = 1 - (1 + rho)(1 - R) > 0 at the positive root, dF/drho = -R (1 - R),
    so dR/drho = R (1 - R) / (1 - (1 + rho)(1 - R)).
    """
    r_inf = r_inf_limit(rho)
    return r_inf * (1 - r_inf) / (1 - (1 + rho) * (1 - r_inf))


def ds_max_drho(rho: float) -> float:
    """Derivative of S_max = 1 - ln(1 + rho) / rho."""
    if not rho > 0:
        raise ValueError(f"rho must be > 0, got {rho}")
    return np.log1p(rho) / rho**2 - 1 / (rho * (1 + rho))


def sweep_rho(rhos: np.ndarray) -> RhoSweep:
    """R_inf, S_max, their derivatives and elasticities for each rho."""
    rhos = np.asarray(rhos, dtype=float)
    r_inf = np.array([r_inf_limit(rho) for rho in rhos])
    s_max = np.array([s_max_limit(rho) for rho in rhos])
    dr = np.array([dr_inf_drho(rho) for rho in rhos])
    ds = np.array([ds_max_drho(rho) for rho in rhos])
    return RhoSweep(
        rho=rhos,
        r_inf=r_inf,
        s_max=s_max,
        dr_inf_drho=dr,
        ds_max_drho=ds,
        r_inf_elasticity=rhos * dr / r_inf,
        s_max_elasticity=rhos * ds / s_max,
    )


def oat_ode(
    base: ModelParams,
    *,
    s0: float,
    name: Literal["beta", "alpha", "s0"],
    factors: np.ndarray,
) -> OatResult:
    """Scale one of beta, alpha, s0 by each factor and solve the ODE."""
    if name not in ("beta", "alpha", "s0"):
        raise ValueError(f"name must be 'beta', 'alpha' or 's0', got {name!r}")

    results = []
    values = []
    for factor in factors:
        if name == "s0":
            params, run_s0, value = base, s0 * factor, s0 * factor
        else:
            value = getattr(base, name) * factor
            params, run_s0 = replace(base, **{name: value}), s0
        results.append(solve_ode(params, s0=run_s0))
        values.append(value)
    return OatResult(
        name=name,
        values=np.array(values),
        r_inf=np.array([res.r_inf for res in results]),
        s_max=np.array([res.s_max for res in results]),
        t_peak=np.array([res.t_peak for res in results]),
    )


def final_size_by_n(
    params: ModelParams, *, n_people: list[int], n_runs: int, seed: int
) -> FinalSizeByN:
    """Mean and std of R_inf over Gillespie runs from one spreader, per population size.

    The mean barely moves with N; the std shrinks like 1/sqrt(N)
    (sudbury1985proportion, pittel1990daley).
    """
    batches = [
        run_monte_carlo(params, n_people=n, n_runs=n_runs, seed=seed, n_grid=2)
        for n in n_people
    ]
    return FinalSizeByN(
        n_people=np.array(n_people),
        mean=np.array([batch.r_inf.mean() for batch in batches]),
        std=np.array([batch.r_inf.std() for batch in batches]),
    )
