"""Conserved quantities of the mean-field model."""

import numpy as np


def first_integral(i_frac: np.ndarray, s_frac: np.ndarray, rho: float) -> np.ndarray:
    """H(I, S) = S + (1 + 1/rho) I - (1/rho) ln I, constant along ODE trajectories."""
    return s_frac + (1 + 1 / rho) * i_frac - np.log(i_frac) / rho
