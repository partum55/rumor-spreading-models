"""Maki–Thompson mean-field equations.

See mathematical_foundation.md and model_specification.md section 6.
"""

import numpy as np


def rhs_mt(t: float, y: np.ndarray, beta: float, alpha: float) -> list[float]:
    """Right-hand side of dI/dt, dS/dt, dR/dt for fractions y = (I, S, R).

    `t` is unused but required by `scipy.integrate.solve_ivp`.
    """
    i_frac, s_frac, r_frac = y
    spread = beta * i_frac * s_frac
    stifle = alpha * s_frac * (s_frac + r_frac)
    return [-spread, spread - stifle, stifle]
