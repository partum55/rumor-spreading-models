import numpy as np
import pandas as pd

from rumor_spreading_models.models import Intervention, ModelParams
from rumor_spreading_models.simulation.stochastic import RunResult, gillespie


def _run_rngs(seed: int, n_runs: int) -> list[np.random.Generator]:
    # one independent stream per run, so run i does not depend on n_runs
    return [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n_runs)
    ]


def run_many(
    params: ModelParams,
    *,
    n_runs: int,
    seed: int,
    intervention: Intervention | None = None,
    early_threshold: float = 0.05,
) -> pd.DataFrame:
    """One row per run with parameters, seed and the outputs of spec section 7.

    `early` marks runs where fewer than early_threshold of the people ever heard
    the rumor. Without forgetting (delta = 0) it is expected to stay False.
    """
    rows = []
    for run, rng in enumerate(_run_rngs(seed, n_runs)):
        result = gillespie(params, rng=rng, intervention=intervention, record=False)
        rows.append(
            {
                "model": params.model,
                "N": params.N,
                "beta": params.beta,
                "alpha": params.alpha,
                "rho": params.rho,
                "k": params.k,
                "delta": params.delta,
                "p": params.p,
                "seed": seed,
                "run": run,
                "r_inf": result.r_inf,
                "heard": result.heard,
                "s_peak": result.s_peak,
                "t_s_peak": result.t_s_peak,
                "t_end": result.t_end,
                "early": result.heard < early_threshold,
            }
        )
    return pd.DataFrame(rows)


def on_grid(result: RunResult, grid: np.ndarray) -> np.ndarray:
    """Fractions (3, n_grid) on a common time grid.

    The state is constant between events, so each grid point takes the last
    state at or before it (step interpolation), model_specification.md section 6.
    """
    index = np.searchsorted(result.t, grid, side="right") - 1
    return result.n[:, index] / result.params.N


def sample_trajectories(
    params: ModelParams,
    *,
    n_runs: int,
    seed: int,
    grid: np.ndarray,
    intervention: Intervention | None = None,
) -> np.ndarray:
    """All runs on one grid, shape (n_runs, 3, n_grid); average over axis 0."""
    return np.stack(
        [
            on_grid(gillespie(params, rng=rng, intervention=intervention), grid)
            for rng in _run_rngs(seed, n_runs)
        ]
    )
