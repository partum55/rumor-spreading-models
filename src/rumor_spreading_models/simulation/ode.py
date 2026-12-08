from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import OptimizeResult

from rumor_spreading_models.models import Intervention, ModelParams, rhs

# spreaders below this fraction count as extinct, model_specification.md section 6
S_STOP = 1e-10


@dataclass(frozen=True)
class OdeResult:
    params: ModelParams
    intervention: Intervention | None
    t: np.ndarray  # (n_points,) time in 1/rate units
    y: np.ndarray  # (3, n_points) rows I, S, R as fractions
    settled: bool  # False means t_max was too short and S is still not small


def _segment(
    params: ModelParams, y0: list[float], t0: float, t_max: float
) -> OptimizeResult:
    def small_s(_t: float, y: np.ndarray) -> float:
        return y[1] - S_STOP

    # direction=-1: without it the event can fire at the start while S still grows
    small_s.terminal = True
    small_s.direction = -1
    return solve_ivp(
        lambda _t, y: rhs(params, y),
        (t0, t_max),
        y0,
        method="DOP853",  # RK45 takes tiny steps at rtol=1e-10
        rtol=1e-10,
        atol=1e-12,
        events=small_s,
        dense_output=True,
    )


def solve_ode(
    params: ModelParams,
    *,
    t_max: float,
    intervention: Intervention | None = None,
    n_points: int = 2001,
) -> OdeResult:
    """Mean-field MT or DK, mathematical_foundation.md. Stops when S < S_STOP."""
    if params.s0 <= S_STOP:
        raise ValueError(f"s0 must be > {S_STOP}, got {params.s0}")
    if t_max <= 0:
        raise ValueError(f"t_max must be > 0, got {t_max}")
    y0 = [1 - params.s0 - params.p, params.s0, params.p]
    t_first = t_max if intervention is None else min(intervention.t_c, t_max)
    segments = [_segment(params, y0, 0.0, t_first)]
    if intervention is not None and segments[0].status == 0 and t_first < t_max:
        after = replace(params, beta=intervention.beta, alpha=intervention.alpha)
        segments.append(_segment(after, segments[0].y[:, -1], t_first, t_max))
    t = np.linspace(0.0, segments[-1].t[-1], n_points)
    y = np.empty((3, n_points))
    first = t <= segments[0].t[-1]
    y[:, first] = segments[0].sol(t[first])
    if len(segments) > 1:
        y[:, ~first] = segments[1].sol(t[~first])
    return OdeResult(params, intervention, t, y, settled=segments[-1].status == 1)
