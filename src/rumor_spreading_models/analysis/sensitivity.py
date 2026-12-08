from collections.abc import Callable

import numpy as np
from scipy.stats import qmc

from rumor_spreading_models.analysis.equilibria import final_size


def dr_inf_drho(rho: float) -> float:
    """dR_inf/drho for R = 1 - exp(-(1+rho) R), by the implicit function theorem.

    F(R, rho) = R - 1 + e^{-(1+rho)R}, so dR/drho = -F_rho / F_R with
    F_rho = -R e^{-(1+rho)R} and F_R = 1 - (1+rho) e^{-(1+rho)R}.
    """
    r = final_size(rho, 0.0, 1e-12)  # s0 -> 0
    decay = np.exp(-(1 + rho) * r)
    return float(r * decay / (1 - (1 + rho) * decay))


def ds_max_drho(rho: float) -> float:
    """d/drho of S_max = 1 - ln(1+rho)/rho (delta = 0, s0 -> 0)."""
    return float((np.log(1 + rho) - rho / (1 + rho)) / rho**2)


def one_at_a_time(
    f: Callable[[np.ndarray], np.ndarray], bounds: np.ndarray, base: np.ndarray
) -> np.ndarray:
    """Output at the low and high end of each parameter, others at base; (k, 2)."""
    k = len(bounds)
    points = np.tile(base, (2 * k, 1))
    for j in range(k):
        points[2 * j, j] = bounds[j, 0]
        points[2 * j + 1, j] = bounds[j, 1]
    return f(points).reshape(k, 2)


def sobol_indices(
    f: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    *,
    n_base: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """First-order and total Sobol indices; f maps (n, k) to (n,).

    Saltelli (2010) estimator for the first order, Jansen for the total order,
    saltelli2008global. Cost is n_base * (k + 2) calls of f; n_base should be a
    power of 2 for the Sobol sequence.
    """
    k = len(bounds)
    low, width = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    sample = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n_base)
    a, b = low + sample[:, :k] * width, low + sample[:, k:] * width
    f_a, f_b = f(a), f(b)
    variance = np.var(np.concatenate([f_a, f_b]))
    first, total = np.empty(k), np.empty(k)
    for j in range(k):
        ab = a.copy()
        ab[:, j] = b[:, j]
        f_ab = f(ab)
        first[j] = np.mean(f_b * (f_ab - f_a)) / variance
        total[j] = 0.5 * np.mean((f_a - f_ab) ** 2) / variance
    return first, total
