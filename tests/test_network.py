import networkx as nx
import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import r_inf_limit
from rumor_spreading_models.models.params import ModelParams
from rumor_spreading_models.simulation.monte_carlo import batch_from_runs
from rumor_spreading_models.simulation.network import simulate_network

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
