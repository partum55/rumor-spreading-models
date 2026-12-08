from dataclasses import dataclass, replace

import numpy as np

from rumor_spreading_models.models import (
    Intervention,
    ModelParams,
    propensities,
    stoichiometry,
)


@dataclass(frozen=True)
class RunResult:
    """One Gillespie run, fields from model_specification.md section 7."""

    params: ModelParams
    intervention: Intervention | None
    t: np.ndarray  # (n_records,) event times
    n: np.ndarray  # (3, n_records) counts of I, S, R
    s_peak: float  # largest fraction of spreaders
    t_s_peak: float

    @property
    def r_inf(self) -> float:
        return float(self.n[2, -1] / self.params.N)

    @property
    def heard(self) -> float:
        # people who learned the rumor during the run; prebunked stiflers did not
        return float((self.params.N - self.n[0, -1] - self.params.n_r0) / self.params.N)

    @property
    def t_end(self) -> float:
        return float(self.t[-1])


def _pick_event(rates: tuple[float, ...], u: float) -> int:
    acc = 0.0
    last_possible = 0
    for j, rate in enumerate(rates):
        if rate > 0:
            last_possible = j
        acc += rate
        if u < acc:
            return j
    return last_possible  # u rounded up to the total


def gillespie(
    params: ModelParams,
    *,
    rng: np.random.Generator,
    intervention: Intervention | None = None,
    record: bool = True,
) -> RunResult:
    """Exact SSA, model_specification.md section 5. Ends when n_S = 0.

    Rates are constant between events, so at t_c we move the clock to t_c,
    switch beta and alpha, and draw the waiting time again (memoryless).
    record=False keeps only the first and the last state.
    """
    n = [params.n_i0, params.k, params.n_r0]
    changes = stoichiometry(params)
    current = params
    pending = intervention
    t = 0.0
    times, states = [t], [tuple(n)]
    s_peak, t_s_peak = n[1], t
    while n[1] > 0:
        rates = propensities(current, (n[0], n[1], n[2]))
        total = sum(rates)
        dt = rng.exponential(1.0 / total)
        if pending is not None and t + dt > pending.t_c:
            t = pending.t_c
            current = replace(params, beta=pending.beta, alpha=pending.alpha)
            pending = None
            continue
        t += dt
        for c, step in enumerate(changes[_pick_event(rates, rng.random() * total)]):
            n[c] += step
        if n[1] > s_peak:
            s_peak, t_s_peak = n[1], t
        if record:
            times.append(t)
            states.append(tuple(n))
    if not record:
        times.append(t)
        states.append(tuple(n))
    return RunResult(
        params,
        intervention,
        np.array(times),
        np.array(states).T,
        s_peak / params.N,
        t_s_peak,
    )
