"""Daley–Kendall mean-field equations (model_specification.md section 6)."""

import numpy as np

from rumor_spreading_models.models.maki_thompson import rhs_mt


def rhs_dk(
    t: float, y: np.ndarray, beta: float, alpha: float, delta: float = 0.0
) -> list[float]:
    """Right-hand side for fractions y = (I, S, R).

    Under our call-counting convention every DK rate is twice the MT rate,
    so the DK solution at time t equals the MT solution at time 2t. Forgetting is
    a single-person event, not a meeting, so delta is not doubled: the equality
    holds for delta > 0 only if DK uses 2 delta.
    """
    d_i, d_s, d_r = (2 * rate for rate in rhs_mt(t, y, beta, alpha))
    forget = delta * y[1]
    return [d_i, d_s - forget, d_r + forget]
