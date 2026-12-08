"""Rates shared by the ODE and stochastic models (model_specification.md section 3)."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ModelParams:
    """Interaction rule and rates of the ISS rumor model."""

    model: Literal["MT", "DK"]
    beta: float  # transmission rate, 1/time
    alpha: float  # stifling rate, 1/time

    def __post_init__(self) -> None:
        if self.model not in ("MT", "DK"):
            raise ValueError(f"model must be 'MT' or 'DK', got {self.model!r}")
        # `not x > 0` also rejects NaN
        if not self.beta > 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if not self.alpha > 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")

    @property
    def rho(self) -> float:
        """Dimensionless beta / alpha, the only parameter of the reduced equations."""
        return self.beta / self.alpha
