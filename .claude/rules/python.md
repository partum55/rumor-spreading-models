---
paths:
  - "src/**"
  - "tests/**"
  - "**/*.py"
  - "**/*.ipynb"
---

# Python code

Comments, docstrings and identifiers in English. `research/model_specification.md` is the contract: code follows its states, events, parameters, outputs and checks.

## Structure

- Compute and display are separate. `models/`, `simulation/`, `analysis/` return arrays, dataclasses or DataFrames and never plot or print. `visualization/` never computes model results.
- One purpose per function, at most two nesting levels, guard clauses first.
- Model parameters and run outputs are `@dataclass(frozen=True)` (e.g. `ModelParams`, `RunResult` with the fields from spec section 7), not dicts or tuples.
- No speculative abstractions: no base class or registry until there is a third model that needs it.

## Numerics

- ODE: `scipy.integrate.solve_ivp` with `rtol=1e-10`, `atol=1e-12`, stop with an event when $S$ drops below `1e-10`.
- Randomness: pass `rng: np.random.Generator` (from `np.random.default_rng(seed)`) explicitly. Never `np.random.seed` or module-level random state.
- Save `seed` and all parameters with every run; results go to files, not only stdout.
- Vectorize with numpy where it is natural; keep a plain loop for Gillespie steps (clarity over speed until it is measured slow).

## Names and types

- Names carry meaning and units: `beta`, `alpha` (rate, 1/time), `rho` (dimensionless), `tau` (dimensionless time), `n_spreaders` (count) vs `s_frac` (fraction).
- Annotate all public function parameters and returns. Allowed union: `X | None`, checked explicitly.
- No `TypeVar`, `Generic`, `Protocol`, `overload`, `cast`, `Any`, `# type: ignore`.
- Flags and options are keyword-only: `def simulate(params, *, seed: int, t_max: float)`.
- Shapes in a short comment where not obvious: `# (n_runs, n_times)`.

## Layout and formatting

- Ruff owns formatting and lint (config in `pyproject.toml`). Run `uv run ruff format` and `uv run ruff check` after changes.
- Inside a block: no blank line between statements of the same kind, one blank line when the kind changes.
- Module order: imports, constants, dataclasses, private helpers, public functions.
- Comments explain why (units, numerical reasons, which equation from the docs), never restate the code. Reference the doc: `# mean-field MT, mathematical_foundation.md`.

## Errors

- No bare `except`, no swallowing errors into `None`/`0`/empty arrays.
- Validate parameters at the entry point: `beta > 0`, `alpha > 0`, `0 < s0 <= 1`, `N >= 2`; raise `ValueError` with the bad value.

## Tests (spec section 8 is the minimum)

- $n_I + n_S + n_R = N$ at every step; all fractions non-negative.
- First integral $H(I,S) = S + (1 + 1/\rho) I - (1/\rho)\ln I$ stays constant along an ODE trajectory.
- $R_\infty$ from the ODE matches the root of $R_\infty = 1 - e^{-(1+\rho)R_\infty}$ (≈ 0.797 for $\rho = 1$, $s_0 \to 0$).
- DK solution at $t$ equals MT solution at $2t$.
- Monte Carlo mean at large $N$ is close to the ODE solution.
- Tests use fixed seeds and explicit tolerances; one test checks one property.
