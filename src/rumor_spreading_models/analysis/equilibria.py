import numpy as np
from scipy.special import lambertw

# imaginary part of W near the branch point is ~sqrt(machine eps), not exactly 0
_IMAG_TOL = 1e-6


def kappa(rho: float, d: float) -> float:
    """Effective parameter (1+rho)/(1+d); equals 1+rho without forgetting."""
    return (1 + rho) / (1 + d)


def _g(rho: float, d: float, i: float, s: float) -> float:
    # H rescaled by rho/(1+d): rho*S/(1+d) + kappa*I - ln I
    return rho * s / (1 + d) + kappa(rho, d) * i - np.log(i)


def final_ignorants(rho: float, d: float, i0: float, s0: float) -> float:
    """Fraction that never hears the rumor, from state (i0, s0) with i0 > 0.

    At the end S = 0, so kappa*I - ln I = G(i0, s0). With x = kappa*I this is
    -x e^{-x} = -kappa e^{-c}, and I_inf < 1/kappa puts x in (0, 1), i.e. the
    principal branch W0. W_{-1} gives the other root, which is > 1/kappa.
    """
    if s0 == 0:
        return i0
    k = kappa(rho, d)
    w = lambertw(-k * np.exp(-_g(rho, d, i0, s0)), k=0)
    if abs(w.imag) > _IMAG_TOL:
        raise ValueError(f"no real root: W = {w}")
    return float(-w.real / k)


def final_size(rho: float, d: float, s0: float, p: float = 0.0) -> float:
    """Fraction that hears the rumor during the outbreak: 1 - p - I_inf."""
    return 1 - p - final_ignorants(rho, d, 1 - s0 - p, s0)


def s_max(rho: float, d: float, i0: float, s0: float) -> float:
    """Peak of S. The peak sits on I = 1/kappa; if i0 <= 1/kappa, S only decays."""
    k = kappa(rho, d)
    if i0 <= 1 / k:
        return s0
    return (1 + d) / rho * (_g(rho, d, i0, s0) - 1 - np.log(k))


def prebunk_threshold(rho: float, d: float) -> float:
    """Initial stifler fraction p* above which S decays from the start (s0 -> 0).

    The rumor grows while (1+rho) I > 1+d, and I(0) = 1 - p, so p* = 1 - 1/kappa.
    """
    return max(0.0, 1 - 1 / kappa(rho, d))
