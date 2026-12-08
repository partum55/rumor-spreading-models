"""Batches of Gillespie runs on a shared time grid (model_specification.md 6)."""

from dataclasses import dataclass

import numpy as np

from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.stochastic import RunResult, simulate


@dataclass(frozen=True)
class MonteCarloResult:
    """All runs of one batch: trajectories on a shared grid plus per-run summaries."""

    params: ModelParams
    n_people: int
    k: int
    seeds: np.ndarray  # (n_runs,) seed of each run, to rerun any single one
    t: np.ndarray  # (n_grid,) shared time grid
    fractions: np.ndarray  # (n_runs, 3, n_grid): I, S, R shares on the grid
    r_inf: np.ndarray  # (n_runs,) final share who heard the rumor
    s_max: np.ndarray  # (n_runs,)
    t_peak: np.ndarray  # (n_runs,)
    t_end: np.ndarray  # (n_runs,)
    p: float = 0.0  # initial share of stiflers (prebunking)
    intervention: Intervention | None = None

    @property
    def mean(self) -> np.ndarray:
        """Mean I, S, R shares over runs, shape (3, n_grid)."""
        return self.fractions.mean(axis=0)

    @property
    def std(self) -> np.ndarray:
        """Standard deviation of I, S, R shares over runs, shape (3, n_grid)."""
        return self.fractions.std(axis=0)


def fractions_on_grid(run: RunResult, grid: np.ndarray) -> np.ndarray:
    """I, S, R shares of one run at the grid times, shape (3, n_grid).

    The state is constant between events, so each grid point takes the last
    state at or before it (step interpolation, not linear). Past the end of
    the run the final state holds.
    """
    idx = np.searchsorted(run.t, grid, side="right") - 1
    counts = np.stack([run.n_ignorants, run.n_spreaders, run.n_stiflers])
    return counts[:, idx] / run.n_people


def batch_from_runs(runs: list[RunResult], *, n_grid: int = 500) -> MonteCarloResult:
    """Put runs of the same setup (well-mixed or on a graph) on a shared grid.

    The grid spans 0 to the latest end time over all runs.
    """
    if not runs:
        raise ValueError("runs must not be empty")
    if n_grid < 2:
        raise ValueError(f"n_grid must be >= 2, got {n_grid}")

    t_end = np.array([run.t_end for run in runs])
    grid = np.linspace(0.0, t_end.max(), n_grid)
    return MonteCarloResult(
        params=runs[0].params,
        n_people=runs[0].n_people,
        k=runs[0].k,
        seeds=np.array([run.seed for run in runs]),
        t=grid,
        fractions=np.stack([fractions_on_grid(run, grid) for run in runs]),
        r_inf=np.array([run.r_inf for run in runs]),
        s_max=np.array([run.s_max for run in runs]),
        t_peak=np.array([run.t_peak for run in runs]),
        t_end=t_end,
        p=runs[0].n_prebunked / runs[0].n_people,
        intervention=runs[0].intervention,
    )


def run_monte_carlo(
    params: ModelParams,
    *,
    n_people: int,
    k: int = 1,
    n_runs: int,
    seed: int,
    n_grid: int = 500,
    p: float = 0.0,
    intervention: Intervention | None = None,
) -> MonteCarloResult:
    """Run n_runs well-mixed trajectories with seeds seed, seed + 1, ...

    With k = 1 the start time of the rumor is random, so the mean trajectory
    is smeared out; compare it with the ODE only when k grows with n_people.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")

    # default_rng hashes each seed through SeedSequence, so consecutive
    # integer seeds still give independent streams
    runs = [
        simulate(params, n_people=n_people, k=k, seed=s, p=p, intervention=intervention)
        for s in range(seed, seed + n_runs)
    ]
    return batch_from_runs(runs, n_grid=n_grid)
