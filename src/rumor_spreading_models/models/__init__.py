from . import daley_kendall, maki_thompson
from .params import Intervention, ModelParams

__all__ = ["Intervention", "ModelParams", "propensities", "rhs", "stoichiometry"]


def rhs(params: ModelParams, y: tuple[float, float, float]) -> list[float]:
    module = maki_thompson if params.model == "MT" else daley_kendall
    return module.rhs(y, params.beta, params.alpha, params.delta)


def propensities(params: ModelParams, n: tuple[int, int, int]) -> tuple[float, ...]:
    module = maki_thompson if params.model == "MT" else daley_kendall
    return module.propensities(n, params.N, params.beta, params.alpha, params.delta)


def stoichiometry(params: ModelParams) -> tuple[tuple[int, int, int], ...]:
    module = maki_thompson if params.model == "MT" else daley_kendall
    return module.STOICHIOMETRY
