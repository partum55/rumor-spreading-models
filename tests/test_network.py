import networkx as nx
import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.monte_carlo import batch_from_runs
from rumor_spreading_models.simulation.network import (
    replay,
    simulate_network,
    simulate_network_events,
)
from rumor_spreading_models.simulation.ode import solve_ode

MT = ModelParams("MT", beta=1.0, alpha=1.0)
DK = ModelParams("DK", beta=1.0, alpha=1.0)
BOTH = [MT, DK]
ER = nx.erdos_renyi_graph(300, 10 / 299, seed=1)


@pytest.mark.parametrize("params", BOTH)
def test_network_conserves_population(params: ModelParams) -> None:
    run = simulate_network(params, ER, seed=1)
    total = run.n_ignorants + run.n_spreaders + run.n_stiflers
    assert (total == 300).all()


@pytest.mark.parametrize("params", BOTH)
def test_network_counts_non_negative(params: ModelParams) -> None:
    run = simulate_network(params, ER, seed=1)
    counts = np.stack([run.n_ignorants, run.n_spreaders, run.n_stiflers])
    assert (counts >= 0).all()


@pytest.mark.parametrize("params", BOTH)
def test_network_moves_only_forward(params: ModelParams) -> None:
    run = simulate_network(params, ER, seed=1)
    assert (np.diff(run.n_ignorants) <= 0).all()
    assert (np.diff(run.n_stiflers) >= 0).all()


@pytest.mark.parametrize("params", BOTH)
def test_network_ends_without_spreaders(params: ModelParams) -> None:
    run = simulate_network(params, ER, seed=1)
    assert run.n_spreaders[-1] == 0


def test_network_same_seed_same_run() -> None:
    first = simulate_network(MT, ER, seed=42)
    second = simulate_network(MT, ER, seed=42)
    np.testing.assert_array_equal(first.t, second.t)


@pytest.mark.parametrize("params", BOTH)
def test_complete_graph_matches_mean_field(params: ModelParams) -> None:
    # everyone is everyone's neighbor: the well-mixed case, up to O(1/N)
    graph = nx.complete_graph(300)
    runs = [simulate_network(params, graph, seed=s) for s in range(20)]
    assert np.mean([run.r_inf for run in runs]) == pytest.approx(
        r_inf_limit(params.rho), abs=0.03
    )


def test_ring_stops_rumor_early() -> None:
    # on a ring a new spreader's only other neighbor is often already informed,
    # so spreaders stifle each other almost at once
    runs = [simulate_network(MT, nx.cycle_graph(1000), seed=s) for s in range(10)]
    assert max(run.r_inf for run in runs) < 0.05


@pytest.mark.parametrize("params", BOTH)
def test_isolated_nodes_never_hear(params: ModelParams) -> None:
    graph = nx.complete_graph(30)
    graph.add_nodes_from(range(30, 50))
    run = simulate_network(params, graph, k=30, seed=0)
    assert run.n_ignorants[-1] >= 20


def test_network_runs_form_a_batch() -> None:
    runs = [simulate_network(MT, ER, seed=s) for s in range(5)]
    batch = batch_from_runs(runs, n_grid=50)
    np.testing.assert_allclose(batch.fractions.sum(axis=1), 1.0)


def test_batch_rejects_empty_list() -> None:
    with pytest.raises(ValueError):
        batch_from_runs([])


@pytest.mark.parametrize(
    ("graph", "k"),
    [(nx.empty_graph(10), 1), (nx.path_graph(5), 0), (nx.path_graph(5), 6)],
)
def test_network_rejects_invalid_setup(graph: nx.Graph, k: int) -> None:
    with pytest.raises(ValueError):
        simulate_network(MT, graph, k=k, seed=0)


FORGETFUL = ModelParams("MT", beta=1.0, alpha=1.0, delta=0.9)


@pytest.mark.parametrize("params", [MT, DK, FORGETFUL])
def test_events_replay_to_final_state(params: ModelParams) -> None:
    run = simulate_network_events(params, ER, seed=3)
    final = replay(run.initial_state, run.events)
    res = run.result
    assert [(final == s).sum() for s in (0, 1, 2)] == [
        res.n_ignorants[-1],
        res.n_spreaders[-1],
        res.n_stiflers[-1],
    ]
    assert len(run.events) == len(res.t) - 1
    np.testing.assert_allclose(run.events[:, 0], res.t[1:])


def test_default_run_unchanged() -> None:
    # values from the code before delta, p and intervention were added
    res = simulate_network(MT, ER, seed=42)
    np.testing.assert_allclose(
        res.t[:5],
        [
            0.0,
            1.2509606263531698,
            1.5616598468157163,
            1.6304907351054645,
            1.783876468007247,
        ],
    )
    assert res.r_inf == pytest.approx(0.7333333333333333)
    assert len(res.t) == 440


def test_prebunked_start_as_stiflers() -> None:
    run = simulate_network_events(MT, nx.complete_graph(200), p=0.2, seed=1)
    assert (run.initial_state == 2).sum() == 40
    assert run.result.n_prebunked == 40
    assert run.result.r_inf == pytest.approx((run.result.n_stiflers[-1] - 40) / 200)


def _mean_major_r_inf(params: ModelParams, **kwargs: object) -> float:
    graph = nx.complete_graph(400)
    runs = [simulate_network(params, graph, seed=s, **kwargs) for s in range(150)]
    # with forgetting about half of the runs die at once: keep only real outbreaks
    return float(np.mean([r.r_inf for r in runs if r.r_inf > 0.2]))


def test_forgetting_on_complete_graph_matches_ode() -> None:
    params = ModelParams("MT", beta=1.0, alpha=1.0, delta=0.5)
    ode = solve_ode(params, s0=1 / 400).r_inf
    assert _mean_major_r_inf(params) == pytest.approx(ode, abs=0.03)


def test_intervention_on_complete_graph_matches_ode() -> None:
    params = ModelParams("MT", beta=3.0, alpha=1.0)
    cut = Intervention(t_c=2.0, beta=3.0, alpha=4.0)
    ode = solve_ode(params, s0=1 / 400, intervention=cut).r_inf
    assert _mean_major_r_inf(params, intervention=cut) == pytest.approx(ode, abs=0.04)


def test_intervention_after_end_changes_nothing() -> None:
    late = Intervention(t_c=1e9, beta=1.0, alpha=4.0)
    base = simulate_network_events(MT, ER, seed=5)
    cut = simulate_network_events(MT, ER, seed=5, intervention=late)
    np.testing.assert_array_equal(base.result.t, cut.result.t)
    np.testing.assert_array_equal(base.events, cut.events)
