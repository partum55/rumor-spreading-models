"""Numerical solution of the mean-field (ODE) rumor equations."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from rumor_spreading_models.models.daley_kendall import rhs_dk
from rumor_spreading_models.models.maki_thompson import rhs_mt
from rumor_spreading_models.models.params import ModelParams

# S below this counts as extinct: the ODE never reaches S = 0 exactly
# (model_specification.md section 6)
S_STOP = 1e-10
# tight tolerances so conservation and the first integral H can be checked
RTOL = 1e-10
ATOL = 1e-12


@dataclass(frozen=True)
class OdeResult:
    """ODE trajectory on a uniform grid from 0 to t_end, plus summary numbers."""

    params: ModelParams
    s0: float
    t: np.ndarray  # (n_points,)
    i_frac: np.ndarray  # (n_points,)
    s_frac: np.ndarray  # (n_points,)
    r_frac: np.ndarray  # (n_points,)
    r_inf: float  # final share of people who heard the rumor
    s_max: float
    t_peak: float  # time of s_max; 0 when S only decreases
    t_end: float  # time when S fell to S_STOP


def _stop_event(t: float, y: np.ndarray, beta: float, alpha: float) -> float:
    return y[1] - S_STOP


# direction=-1: fire only when S falls through S_STOP, never while it still grows
_stop_event.terminal = True
_stop_event.direction = -1


def _peak_event(t: float, y: np.ndarray, beta: float, alpha: float) -> float:
    # dS/dt = 0 exactly when I = 1 / (1 + rho), i.e. (beta + alpha) I = alpha
    return (beta + alpha) * y[0] - alpha


_peak_event.direction = -1


def solve_ode(
    params: ModelParams, *, s0: float, t_max: float = 1e4, n_points: int = 1000
) -> OdeResult:
    """Integrate from I = 1 - s0, S = s0, R = 0 until S falls to S_STOP.

    `t_max` only guards against a run that never ends; raise it for very small rho.
    """
    if not S_STOP < s0 <= 1:
        raise ValueError(f"s0 must be in ({S_STOP}, 1], got {s0}")
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")

    rhs = rhs_mt if params.model == "MT" else rhs_dk
    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        [1.0 - s0, s0, 0.0],
        method="DOP853",
        args=(params.beta, params.alpha),
        events=(_stop_event, _peak_event),
        dense_output=True,
        rtol=RTOL,
        atol=ATOL,
    )
    if sol.status != 1:
        raise RuntimeError(
            f"S did not fall to {S_STOP} by t_max={t_max}: {sol.message}"
        )

    t_end = float(sol.t_events[0][0])
    t = np.linspace(0.0, t_end, n_points)
    i_frac, s_frac, r_frac = sol.sol(t)
    peaks = sol.t_events[1]
    # no peak event means I(0) <= 1 / (1 + rho): S decreases from the start
    t_peak = float(peaks[0]) if peaks.size else 0.0
    s_max = float(sol.sol(t_peak)[1])
    return OdeResult(
        params=params,
        s0=s0,
        t=t,
        i_frac=i_frac,
        s_frac=s_frac,
        r_frac=r_frac,
        r_inf=float(r_frac[-1]),
        s_max=s_max,
        t_peak=t_peak,
        t_end=t_end,
    )
