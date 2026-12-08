"""Numerical solution of the mean-field (ODE) rumor equations."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import OptimizeResult

from rumor_spreading_models.models.daley_kendall import rhs_dk
from rumor_spreading_models.models.maki_thompson import rhs_mt
from rumor_spreading_models.models.params import Intervention, ModelParams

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
    r_inf: float  # final share of people who heard the rumor (R at the end minus p)
    s_max: float
    t_peak: float  # time of s_max; 0 when S only decreases
    t_end: float  # time when S fell to S_STOP
    p: float = 0.0  # initial share of stiflers (prebunking), R(0) = p
    intervention: Intervention | None = None


def _events(params: ModelParams) -> tuple[Callable, Callable]:
    # dS/dt = 0 where (1 + rho) I = 1 + d, so S peaks as I falls through i_peak
    i_peak = (1 + params.delta_ratio) / (1 + params.rho)

    def stop(_t: float, y: np.ndarray, *_rates: float) -> float:
        return y[1] - S_STOP

    # direction=-1: fire only when S falls through S_STOP, never while it still grows
    stop.terminal = True
    stop.direction = -1

    def peak(_t: float, y: np.ndarray, *_rates: float) -> float:
        return y[0] - i_peak

    peak.direction = -1
    return stop, peak


def _segment(
    params: ModelParams, y0: list[float], t0: float, t_max: float
) -> OptimizeResult:
    rhs = rhs_mt if params.model == "MT" else rhs_dk
    return solve_ivp(
        rhs,
        (t0, t_max),
        y0,
        method="DOP853",
        args=(params.beta, params.alpha, params.delta),
        events=_events(params),
        dense_output=True,
        rtol=RTOL,
        atol=ATOL,
    )


def solve_ode(
    params: ModelParams,
    *,
    s0: float,
    p: float = 0.0,
    intervention: Intervention | None = None,
    t_max: float = 1e4,
    n_points: int = 1000,
) -> OdeResult:
    """Integrate from I = 1 - s0 - p, S = s0, R = p until S falls to S_STOP.

    With an intervention, beta and alpha switch at t_c and the state at t_c is
    the start of the second segment. `t_max` only guards against a run that
    never ends; raise it for very small rho.
    """
    if not S_STOP < s0 <= 1:
        raise ValueError(f"s0 must be in ({S_STOP}, 1], got {s0}")
    if not 0 <= p < 1 or s0 + p > 1:
        raise ValueError(f"p must be in [0, 1) with s0 + p <= 1, got p={p}, s0={s0}")
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")

    start, switch = params, intervention
    if switch is not None and switch.t_c == 0:  # zero-length first segment
        start, switch = replace(params, beta=switch.beta, alpha=switch.alpha), None
    y0 = [1.0 - s0 - p, s0, p]
    t_first = t_max if switch is None else min(switch.t_c, t_max)
    segments = [_segment(start, y0, 0.0, t_first)]
    if switch is not None and segments[0].status == 0 and t_first < t_max:
        after = replace(start, beta=switch.beta, alpha=switch.alpha)
        segments.append(_segment(after, segments[0].y[:, -1], t_first, t_max))
    if segments[-1].status != 1:
        raise RuntimeError(
            f"S did not fall to {S_STOP} by t_max={t_max}: {segments[-1].message}"
        )

    t_end = float(segments[-1].t_events[0][0])
    t = np.linspace(0.0, t_end, n_points)
    y = np.empty((3, n_points))
    first = t <= segments[0].t[-1]
    y[:, first] = segments[0].sol(t[first])
    if len(segments) > 1:
        y[:, ~first] = segments[1].sol(t[~first])
    t_peak, s_max = _peak(segments, s0)
    return OdeResult(
        params=params,
        s0=s0,
        t=t,
        i_frac=y[0],
        s_frac=y[1],
        r_frac=y[2],
        r_inf=float(y[2, -1]) - p,
        s_max=s_max,
        t_peak=t_peak,
        t_end=t_end,
        p=p,
        intervention=intervention,
    )


def _peak(segments: list[OptimizeResult], s0: float) -> tuple[float, float]:
    """Time and height of the global maximum of S.

    Candidates: the start, each peak event, and the switch time, because an
    intervention can turn a rising S around without any peak event.
    """
    candidates = [(0.0, s0)]
    for segment in segments:
        candidates += [
            (float(te), float(segment.sol(te)[1])) for te in segment.t_events[1]
        ]
    if len(segments) > 1:
        t_switch = float(segments[0].t[-1])
        candidates.append((t_switch, float(segments[0].sol(t_switch)[1])))
    return max(candidates, key=lambda candidate: candidate[1])
