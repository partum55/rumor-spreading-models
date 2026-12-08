import pytest

from rumor_spreading_models.models import ModelParams, propensities, rhs, stoichiometry


def make(model: str = "MT", **kw: float) -> ModelParams:
    return ModelParams(model, **{"N": 1000, "beta": 2.0, "alpha": 1.0, **kw})


@pytest.mark.parametrize(
    "kw",
    [
        {"model": "XX"},
        {"N": 1},
        {"beta": 0.0},
        {"alpha": -1.0},
        {"delta": -0.1},
        {"p": 1.0},
        {"k": 0},
        {"k": 600, "p": 0.5},
    ],
)
def test_invalid_params_raise(kw: dict) -> None:
    with pytest.raises(ValueError):
        make(**kw)


def test_derived_quantities() -> None:
    params = make(k=10, p=0.2)
    assert params.rho == 2.0
    assert params.s0 == 0.01
    assert params.n_i0 == 1000 - 10 - 200


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_rhs_conserves_total(model: str) -> None:
    drift = rhs(make(model, delta=0.3), (0.5, 0.3, 0.2))
    assert sum(drift) == pytest.approx(0.0, abs=1e-15)


def test_dk_rhs_is_twice_mt_without_forgetting() -> None:
    y = (0.5, 0.3, 0.2)
    mt, dk = rhs(make("MT"), y), rhs(make("DK"), y)
    assert dk == pytest.approx([2 * v for v in mt])


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_single_spreader_never_stops_first(model: str) -> None:
    # first event is always a transmission: no early extinction without forgetting
    a = propensities(make(model), (999, 1, 0))
    assert a[0] > 0
    assert all(rate == 0 for rate in a[1:])


@pytest.mark.parametrize("model", ["MT", "DK"])
def test_event_table_matches_mean_field(model: str) -> None:
    # sum_j a_j * nu_j / N equals the mean-field rhs up to O(1/N)
    params = make(model, N=10**6, delta=0.3)
    n = (500_000, 300_000, 200_000)
    rates, changes = propensities(params, n), stoichiometry(params)
    drift = [
        sum(a * nu[c] for a, nu in zip(rates, changes, strict=True)) / params.N
        for c in range(3)
    ]
    expected = rhs(params, (0.5, 0.3, 0.2))
    assert drift == pytest.approx(expected, abs=1e-5)
