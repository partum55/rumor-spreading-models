STOICHIOMETRY = (
    (-1, 1, 0),  # S meets I (either one called)
    (0, -2, 2),  # two S meet: both become R
    (0, -1, 1),  # S meets R (either one called)
    (0, -1, 1),  # forgetting S -> R
)  # changes of (n_I, n_S, n_R), model_specification.md section 5


def rhs(
    y: tuple[float, float, float], beta: float, alpha: float, delta: float
) -> list[float]:
    """Mean-field DK: meetings count in both directions (x2), forgetting does not."""
    i, s, r = y
    return [
        -2 * beta * i * s,
        2 * beta * i * s - 2 * alpha * s * (s + r) - delta * s,
        2 * alpha * s * (s + r) + delta * s,
    ]


def propensities(
    n: tuple[int, int, int], n_total: int, beta: float, alpha: float, delta: float
) -> tuple[float, ...]:
    """Exact event rates; a_2 = 0 when n_S <= 1."""
    n_i, n_s, n_r = n
    return (
        2 * beta * n_s * n_i / n_total,
        alpha * n_s * (n_s - 1) / n_total,
        2 * alpha * n_s * n_r / n_total,
        delta * n_s,
    )
