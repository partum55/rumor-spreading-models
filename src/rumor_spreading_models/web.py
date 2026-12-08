"""One call for the browser app: graph, network run, ODE and theory as plain lists.

Runs inside Pyodide, so this module and everything it imports may use only
numpy, scipy and networkx.
"""

from typing import Literal

import networkx as nx
import numpy as np

from rumor_spreading_models.analysis.equilibria import (
    final_size,
    prebunk_threshold,
    s_max_from_state,
)
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.network import simulate_network_events
from rumor_spreading_models.simulation.ode import solve_ode

GRAPH_KINDS = ("ba", "ws", "er", "complete")
MAX_PEOPLE = 500  # keeps the layout and the animation light in a browser tab
ODE_POINTS = 300


def _build_graph(kind: str, n_people: int, seed: int) -> nx.Graph:
    if kind == "ba":
        return nx.barabasi_albert_graph(n_people, 2, seed=seed)
    if kind == "ws":
        return nx.watts_strogatz_graph(n_people, 6, 0.1, seed=seed)
    if kind == "er":
        return nx.erdos_renyi_graph(n_people, 4 / (n_people - 1), seed=seed)
    if kind == "complete":
        return nx.complete_graph(n_people)
    raise ValueError(f"graph_kind must be one of {GRAPH_KINDS}, got {kind!r}")


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Evenly spread points on a unit sphere, shape (n_points, 3)."""
    k = np.arange(n_points) + 0.5
    polar = np.arccos(1 - 2 * k / n_points)
    azimuth = np.pi * (1 + 5**0.5) * k  # golden angle steps
    return np.column_stack(
        [
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        ]
    )


def _positions(graph: nx.Graph, kind: str, seed: int, *, dim: int = 2) -> np.ndarray:
    """Node coordinates scaled to [0, 1] on every axis, shape (n_people, dim)."""
    n_people = graph.number_of_nodes()
    if kind == "complete" and dim == 3:  # a force layout of a clique is a blob
        xy = _fibonacci_sphere(n_people)
    elif kind == "complete":
        layout = nx.circular_layout(graph)
        xy = np.array([layout[v] for v in range(n_people)])
    else:
        layout = nx.spring_layout(graph, dim=dim, seed=seed)
        xy = np.array([layout[v] for v in range(n_people)])
    span = xy.max(axis=0) - xy.min(axis=0)
    return (xy - xy.min(axis=0)) / np.where(span > 0, span, 1.0)


def run_scenario(
    *,
    model: Literal["MT", "DK"],
    rho: float,
    delta_ratio: float,
    p: float,
    n_people: int,
    graph_kind: str,
    k: int,
    seed: int,
    t_c: float | None = None,
    alpha_factor: float = 1.0,
) -> dict[str, object]:
    """Simulate one rumor on a fresh graph and return everything the page draws.

    Time is in units of 1/alpha (alpha = 1, beta = rho, delta = delta_ratio).
    With t_c set, alpha is multiplied by alpha_factor from t_c on (debunking).
    """
    if not 2 <= n_people <= MAX_PEOPLE:
        raise ValueError(f"n_people must be in [2, {MAX_PEOPLE}], got {n_people}")
    params = ModelParams(model, beta=rho, alpha=1.0, delta=delta_ratio)
    cut = None
    if t_c is not None:
        cut = Intervention(t_c=t_c, beta=rho, alpha=alpha_factor)
    graph = _build_graph(graph_kind, n_people, seed)
    run = simulate_network_events(params, graph, k=k, seed=seed, p=p, intervention=cut)

    s0 = k / n_people
    d = params.delta_ratio
    ode = solve_ode(params, s0=s0, p=p, intervention=cut)
    pick = np.linspace(0, len(ode.t) - 1, min(ODE_POINTS, len(ode.t))).astype(int)
    res = run.result
    return {
        "positions": _positions(graph, graph_kind, seed).tolist(),
        "positions3": _positions(graph, graph_kind, seed, dim=3).tolist(),
        "edges": [[int(u), int(v)] for u, v in graph.edges],
        "initial_state": run.initial_state.tolist(),
        "events": run.events.tolist(),
        "ode": {
            "t": ode.t[pick].tolist(),
            "i": ode.i_frac[pick].tolist(),
            "s": ode.s_frac[pick].tolist(),
            "r": ode.r_frac[pick].tolist(),
        },
        "theory": {
            # closed forms hold without an intervention; the ODE covers it
            "r_inf": final_size(params.rho, d, s0, p),
            "s_max": s_max_from_state(params.rho, d, 1 - s0 - p, s0),
            "p_star": prebunk_threshold(params.rho, d),
            "r_inf_ode": ode.r_inf,
            "s_max_ode": ode.s_max,
        },
        "run": {
            "r_inf": float(res.r_inf),
            "s_max": float(res.s_max),
            "t_peak": res.t_peak,
            "t_end": res.t_end,
            "n_people": res.n_people,
        },
    }
