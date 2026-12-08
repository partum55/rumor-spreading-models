"""Exact stochastic simulation (Gillespie SSA) of the MT and DK rumor models.

Event tables and the algorithm: model_specification.md section 5.
"""

from dataclasses import dataclass

import numpy as np

from rumor_spreading_models.models.params import Intervention, ModelParams


@dataclass(frozen=True)
class RunResult:
    """One stochastic run: parameters, trajectory and summary (spec section 7)."""

    params: ModelParams
    n_people: int
    k: int  # initial spreaders
    seed: int
    t: np.ndarray  # (n_events + 1,) event times, state is constant in between
    n_ignorants: np.ndarray  # (n_events + 1,)
    n_spreaders: np.ndarray  # (n_events + 1,)
    n_stiflers: np.ndarray  # (n_events + 1,)
    r_inf: float  # final share of people who heard the rumor
    s_max: float  # peak share of spreaders
    t_peak: float  # first time the peak was reached
    t_end: float  # time the last spreader stopped
    n_prebunked: int = 0  # stiflers at the start, they never heard the rumor
    intervention: Intervention | None = None


def _mt_step(
    n_i: int,
    n_s: int,
    n_r: int,
    n_people: int,
    beta: float,
    alpha: float,
    delta: float,
    u: float,
) -> tuple[float, int, int, int]:
    """Total rate and change (dI, dS, dR) of one MT event picked by u in [0, 1)."""
    spread = beta * n_s * n_i / n_people
    # the caller becomes a stifler after calling another spreader or a stifler
    stifle = alpha * n_s * (n_s - 1 + n_r) / n_people
    forget = delta * n_s  # S -> R without a meeting
    total = spread + stifle + forget
    if u * total < spread:
        return total, -1, 1, 0
    return total, 0, -1, 1


def _dk_step(
    n_i: int,
    n_s: int,
    n_r: int,
    n_people: int,
    beta: float,
    alpha: float,
    delta: float,
    u: float,
) -> tuple[float, int, int, int]:
    """Total rate and change (dI, dS, dR) of one DK event picked by u in [0, 1)."""
    # factor 2: in DK both call directions count (spec section 2)
    spread = 2 * beta * n_s * n_i / n_people
    both_stop = alpha * n_s * (n_s - 1) / n_people  # S + S -> R + R
    meet_stifler = 2 * alpha * n_s * n_r / n_people  # S + R -> R + R
    forget = delta * n_s  # S -> R without a meeting
    total = spread + both_stop + meet_stifler + forget
    pick = u * total
    if pick < spread:
        return total, -1, 1, 0
    if pick < spread + both_stop:
        return total, 0, -2, 2
    return total, 0, -1, 1


def simulate(
    params: ModelParams,
    *,
    n_people: int,
    k: int = 1,
    seed: int,
    p: float = 0.0,
    intervention: Intervention | None = None,
) -> RunResult:
    """Run one Gillespie trajectory from k spreaders until no spreader is left.

    p is the initial share of stiflers (prebunking). With an intervention, beta
    and alpha switch at t_c: rates are constant between events, so the clock
    moves to t_c and the waiting time is drawn again (memoryless).
    """
    if n_people < 2:
        raise ValueError(f"n_people must be >= 2, got {n_people}")
    if not 1 <= k <= n_people:
        raise ValueError(f"k must be in [1, n_people], got {k}")
    if not 0 <= p < 1:
        raise ValueError(f"p must be in [0, 1), got {p}")
    n_prebunked = round(p * n_people)
    if k + n_prebunked > n_people:
        raise ValueError(f"k + p * n_people must be <= n_people, got p={p}, k={k}")

    step = _mt_step if params.model == "MT" else _dk_step
    rng = np.random.default_rng(seed)
    beta, alpha, pending = params.beta, params.alpha, intervention
    # every event moves at least one person one stage along I -> S -> R,
    # so a run has at most 2 * n_people events
    max_events = 2 * n_people + 1
    t = np.zeros(max_events)
    states = np.zeros((max_events, 3), dtype=np.int64)  # columns: I, S, R
    n_i, n_s, n_r = n_people - k - n_prebunked, k, n_prebunked
    states[0] = n_i, n_s, n_r
    now = 0.0
    n_events = 0

    # plain loop for clarity (python.md); n_s = 0 is absorbing, all rates vanish
    while n_s > 0:
        total, d_i, d_s, d_r = step(
            n_i, n_s, n_r, n_people, beta, alpha, params.delta, rng.random()
        )
        wait = rng.exponential(1 / total)
        if pending is not None and now + wait > pending.t_c:
            now, beta, alpha, pending = pending.t_c, pending.beta, pending.alpha, None
            continue
        now += wait
        n_i, n_s, n_r = n_i + d_i, n_s + d_s, n_r + d_r
        n_events += 1
        t[n_events] = now
        states[n_events] = n_i, n_s, n_r

    t = t[: n_events + 1]
    n_ignorants, n_spreaders, n_stiflers = states[: n_events + 1].T
    peak = int(np.argmax(n_spreaders))
    return RunResult(
        params=params,
        n_people=n_people,
        k=k,
        seed=seed,
        t=t,
        n_ignorants=n_ignorants,
        n_spreaders=n_spreaders,
        n_stiflers=n_stiflers,
        r_inf=(n_r - n_prebunked) / n_people,
        s_max=n_spreaders[peak] / n_people,
        t_peak=float(t[peak]),
        t_end=now,
        n_prebunked=n_prebunked,
        intervention=intervention,
    )
