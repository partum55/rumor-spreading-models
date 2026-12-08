import numpy as np


def reduced_rhs(rho: float, d: float, i: float, s: float) -> np.ndarray:
    """Reduced system in dimensionless time, mathematical_foundation.md."""
    return np.array([-rho * i * s, s * ((1 + rho) * i - 1 - d)])


def jacobian(rho: float, d: float, i: float, s: float) -> np.ndarray:
    return np.array(
        [
            [-rho * s, -rho * i],
            [(1 + rho) * s, (1 + rho) * i - 1 - d],
        ]
    )


def equilibrium_eigenvalues(rho: float, d: float, i_star: float) -> tuple[float, float]:
    """Eigenvalues at (I*, 0): 0 along the line of equilibria, then (1+rho)I* - 1 - d.

    The zero eigenvalue makes the point non-hyperbolic, so stability of the
    transverse direction is read from the sign of the second one and confirmed
    through the first integral H.
    """
    return 0.0, (1 + rho) * i_star - 1 - d
