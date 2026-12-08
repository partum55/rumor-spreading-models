from dataclasses import dataclass


@dataclass(frozen=True)
class ModelParams:
    """Model parameters, model_specification.md section 3. Rates are in 1/time."""

    model: str  # "MT" or "DK"
    N: int
    beta: float
    alpha: float = 1.0
    k: int = 1  # initial number of spreaders, s0 = k/N
    delta: float = 0.0  # forgetting S -> R, 0 is the classical model
    p: float = 0.0  # initial fraction of stiflers (prebunking)

    def __post_init__(self) -> None:
        if self.model not in ("MT", "DK"):
            raise ValueError(f"model must be 'MT' or 'DK', got {self.model!r}")
        if self.N < 2:
            raise ValueError(f"N must be >= 2, got {self.N}")
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.delta < 0:
            raise ValueError(f"delta must be >= 0, got {self.delta}")
        if not 0 <= self.p < 1:
            raise ValueError(f"p must be in [0, 1), got {self.p}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if self.k + round(self.p * self.N) > self.N:
            raise ValueError(
                f"k + p*N must be <= N, got k={self.k}, p={self.p}, N={self.N}"
            )

    @property
    def rho(self) -> float:
        return self.beta / self.alpha

    @property
    def delta_ratio(self) -> float:
        # forgetting relative to the pair-meeting time scale: that scale is alpha
        # in MT and 2*alpha in DK, so it enters the reduced system as d = delta/scale
        scale = self.alpha if self.model == "MT" else 2 * self.alpha
        return self.delta / scale

    @property
    def s0(self) -> float:
        return self.k / self.N

    @property
    def n_r0(self) -> int:
        return round(self.p * self.N)

    @property
    def n_i0(self) -> int:
        return self.N - self.k - self.n_r0


@dataclass(frozen=True)
class Intervention:
    """At time t_c the rates beta and alpha switch to new values."""

    t_c: float
    beta: float
    alpha: float

    def __post_init__(self) -> None:
        if self.t_c < 0:
            raise ValueError(f"t_c must be >= 0, got {self.t_c}")
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
