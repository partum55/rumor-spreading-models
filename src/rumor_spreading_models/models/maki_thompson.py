STOICHIOMETRY = (
    (-1, 1, 0),  # S calls I: transmission
    (0, -1, 1),  # S calls S or R: the caller becomes R
    (0, -1, 1),  # forgetting S -> R
)  # changes of (n_I, n_S, n_R), model_specification.md section 5


def rhs(
    y: tuple[float, float, float], beta: float, alpha: float, delta: float
) -> list[float]:
    """Mean-field MT for fractions, mathematical_foundation.md (MT)."""
    i, s, r = y
    return [
        -beta * i * s,
        beta * i * s - alpha * s * (s + r) - delta * s,
        alpha * s * (s + r) + delta * s,
    ]


def propensities(
    n: tuple[int, int, int], n_total: int, beta: float, alpha: float, delta: float
) -> tuple[float, ...]:
    """Exact event rates, without the approximation n_S - 1 ~ n_S."""
    n_i, n_s, n_r = n
    return (
        beta * n_s * n_i / n_total,
        alpha * n_s * (n_s - 1 + n_r) / n_total,
        delta * n_s,
    )
