"""Exact stochastic simulation (Gillespie SSA) of the MT and DK rumor models.

Event tables and the algorithm: model_specification.md section 5.
"""

from dataclasses import dataclass

import numpy as np

from rumor_spreading_models.models.params import ModelParams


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


def _mt_step(
    n_i: int, n_s: int, n_r: int, n_people: int, beta: float, alpha: float, u: float
) -> tuple[float, int, int, int]:
    """Total rate and change (dI, dS, dR) of one MT event picked by u in [0, 1)."""
    spread = beta * n_s * n_i / n_people
    # the caller becomes a stifler after calling another spreader or a stifler
    stifle = alpha * n_s * (n_s - 1 + n_r) / n_people
    total = spread + stifle
    if u * total < spread:
        return total, -1, 1, 0
    return total, 0, -1, 1


def _dk_step(
    n_i: int, n_s: int, n_r: int, n_people: int, beta: float, alpha: float, u: float
) -> tuple[float, int, int, int]:
    """Total rate and change (dI, dS, dR) of one DK event picked by u in [0, 1)."""
    # factor 2: in DK both call directions count (spec section 2)
    spread = 2 * beta * n_s * n_i / n_people
    both_stop = alpha * n_s * (n_s - 1) / n_people  # S + S -> R + R
    meet_stifler = 2 * alpha * n_s * n_r / n_people  # S + R -> R + R
    total = spread + both_stop + meet_stifler
    pick = u * total
    if pick < spread:
        return total, -1, 1, 0
    if pick < spread + both_stop:
        return total, 0, -2, 2
    return total, 0, -1, 1


def simulate(params: ModelParams, *, n_people: int, k: int = 1, seed: int) -> RunResult:
    """Run one Gillespie trajectory from k spreaders until no spreader is left."""
    if n_people < 2:
        raise ValueError(f"n_people must be >= 2, got {n_people}")
    if not 1 <= k <= n_people:
        raise ValueError(f"k must be in [1, n_people], got {k}")

    step = _mt_step if params.model == "MT" else _dk_step
    rng = np.random.default_rng(seed)
    # every event moves at least one person one stage along I -> S -> R,
    # so a run has at most 2 * n_people events
    max_events = 2 * n_people + 1
    t = np.zeros(max_events)
    states = np.zeros((max_events, 3), dtype=np.int64)  # columns: I, S, R
    n_i, n_s, n_r = n_people - k, k, 0
    states[0] = n_i, n_s, n_r
    now = 0.0
    n_events = 0

    # plain loop for clarity (python.md); n_s = 0 is absorbing, all rates vanish
    while n_s > 0:
        total, d_i, d_s, d_r = step(
            n_i, n_s, n_r, n_people, params.beta, params.alpha, rng.random()
        )
        now += rng.exponential(1 / total)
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
        r_inf=n_r / n_people,
        s_max=n_spreaders[peak] / n_people,
        t_peak=float(t[peak]),
        t_end=now,
    )
