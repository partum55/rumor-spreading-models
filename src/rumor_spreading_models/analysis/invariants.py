import numpy as np


def first_integral(rho: float, d: float, i: np.ndarray, s: np.ndarray) -> np.ndarray:
    """H(I,S) = S + (1+1/rho) I - ((1+d)/rho) ln I, constant along trajectories.

    d = delta/alpha for MT, delta/(2 alpha) for DK (`ModelParams.delta_ratio`);
    d = 0 gives the classical integral from model_specification.md section 6.
    """
    return s + (1 + 1 / rho) * i - ((1 + d) / rho) * np.log(i)


def first_integral_drift(rho: float, d: float, i: np.ndarray, s: np.ndarray) -> float:
    """Largest deviation of H from its initial value along a trajectory."""
    h = first_integral(rho, d, i, s)
    return float(np.max(np.abs(h - h[0])))
