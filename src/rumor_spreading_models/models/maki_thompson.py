"""Maki–Thompson mean-field equations.

See mathematical_foundation.md and model_specification.md section 6.
"""

import numpy as np


def rhs_mt(
    t: float, y: np.ndarray, beta: float, alpha: float, delta: float = 0.0
) -> list[float]:
    """Right-hand side of dI/dt, dS/dt, dR/dt for fractions y = (I, S, R).

    `t` is unused but required by `scipy.integrate.solve_ivp`. delta is the
    forgetting rate S -> R; 0 gives the classical model.
    """
    i_frac, s_frac, r_frac = y
    spread = beta * i_frac * s_frac
    stifle = alpha * s_frac * (s_frac + r_frac)
    forget = delta * s_frac
    return [-spread, spread - stifle - forget, stifle + forget]
