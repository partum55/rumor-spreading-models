"""Rates shared by the ODE and stochastic models (model_specification.md section 3)."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelParams:
    """Interaction rule and rates of the ISS rumor model."""

    model: Literal["MT", "DK"]
    beta: float  # transmission rate, 1/time
    alpha: float  # stifling rate, 1/time
    delta: float = 0.0  # forgetting S -> R without a meeting, 1/time; 0 is classical

    def __post_init__(self) -> None:
        if self.model not in ("MT", "DK"):
            raise ValueError(f"model must be 'MT' or 'DK', got {self.model!r}")
        # `not x > 0` also rejects NaN
        if not self.beta > 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if not self.alpha > 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not self.delta >= 0:
            raise ValueError(f"delta must be >= 0, got {self.delta}")

    @property
    def rho(self) -> float:
        """Dimensionless beta / alpha, the only parameter of the reduced equations."""
        return self.beta / self.alpha

    @property
    def delta_ratio(self) -> float:
        """Forgetting relative to the pair-meeting time scale, d in the reduced system.

        That scale is alpha in MT and 2 alpha in DK, where meetings count both ways.
        """
        scale = self.alpha if self.model == "MT" else 2 * self.alpha
        return self.delta / scale


@dataclass(frozen=True)
class Intervention:
    """At time t_c the rates beta and alpha switch to new values."""

    t_c: float
    beta: float
    alpha: float

    def __post_init__(self) -> None:
        if not self.t_c >= 0:
            raise ValueError(f"t_c must be >= 0, got {self.t_c}")
        if not self.beta > 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if not self.alpha > 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
