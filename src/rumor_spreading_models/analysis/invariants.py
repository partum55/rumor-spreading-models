"""Conserved quantities of the mean-field model."""

import numpy as np


def first_integral(
    i_frac: np.ndarray, s_frac: np.ndarray, rho: float, d: float = 0.0
) -> np.ndarray:
    """H(I, S) = S + (1 + 1/rho) I - ((1 + d)/rho) ln I, constant along trajectories.

    d is `ModelParams.delta_ratio` (forgetting); d = 0 is the classical integral.
    """
    return s_frac + (1 + 1 / rho) * i_frac - (1 + d) * np.log(i_frac) / rho


def first_integral_drift(
    i_frac: np.ndarray, s_frac: np.ndarray, rho: float, d: float = 0.0
) -> float:
    """Largest deviation of H from its initial value along a trajectory."""
    h = first_integral(i_frac, s_frac, rho, d)
    return float(np.max(np.abs(h - h[0])))
