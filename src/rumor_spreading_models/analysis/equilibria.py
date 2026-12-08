"""Closed-form limits of the mean-field model for s0 -> 0.

Both follow from the first integral H.
"""

import numpy as np
from scipy.optimize import brentq


def r_inf_limit(rho: float) -> float:
    """Final share who heard the rumor: positive root of R = 1 - exp(-(1 + rho) R)."""
    if not rho > 0:
        raise ValueError(f"rho must be > 0, got {rho}")
    # expm1 keeps precision near R = 0, where the trivial root sits;
    # f < 0 just right of 0 and f(1) = exp(-(1 + rho)) > 0, so the bracket holds
    return brentq(lambda r: r + np.expm1(-(1 + rho) * r), 1e-9, 1.0, xtol=1e-15)


def s_max_limit(rho: float) -> float:
    """Peak share of spreaders: S_max = 1 - ln(1 + rho) / rho."""
    if not rho > 0:
        raise ValueError(f"rho must be > 0, got {rho}")
    return 1.0 - np.log1p(rho) / rho
