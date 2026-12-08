"""Agent-level rumor simulation on a contact graph.

Clocks per person from model_specification.md section 5 ("agent-based"),
with "a random person" replaced by "a random neighbor in the graph".
A call that does not match the rule (e.g. a spreader calls a spreader on the
transmission clock) changes nothing; such null events keep the process exact.
"""

import networkx as nx
import numpy as np

from rumor_spreading_models.models.params import ModelParams
from rumor_spreading_models.simulation.stochastic import RunResult

IGNORANT, SPREADER, STIFLER = 0, 1, 2


class _Members:
    """Nodes in one state with O(1) add, remove and uniform random pick."""

    def __init__(self, nodes: list[int]) -> None:
        self.items = list(nodes)
        self.pos = {node: i for i, node in enumerate(self.items)}

    def __len__(self) -> int:
        return len(self.items)

    def add(self, node: int) -> None:
        self.pos[node] = len(self.items)
        self.items.append(node)

    def remove(self, node: int) -> None:
        # swap the last item into the freed slot
        i = self.pos.pop(node)
        last = self.items.pop()
        if last != node:
            self.items[i] = last
            self.pos[last] = i

    def pick(self, rng: np.random.Generator) -> int:
        return self.items[rng.integers(len(self.items))]


class _Population:
    """Node states, neighbor lists and the call rules of MT and DK."""

    def __init__(
        self, neighbors: list[list[int]], spreaders: list[int], rng: np.random.Generator
    ) -> None:
        self.neighbors = neighbors
        self.rng = rng
        self.state = np.full(len(neighbors), IGNORANT, dtype=np.int8)
        self.state[spreaders] = SPREADER
        is_spreader = set(spreaders)
        ignorants = [v for v in range(len(neighbors)) if v not in is_spreader]
        self.groups = (_Members(ignorants), _Members(spreaders), _Members([]))

    def counts(self) -> tuple[int, int, int]:
        return len(self.groups[0]), len(self.groups[1]), len(self.groups[2])

    def move(self, node: int, new_state: int) -> None:
        self.groups[self.state[node]].remove(node)
        self.groups[new_state].add(node)
        self.state[node] = new_state

    def random_neighbor(self, node: int) -> int | None:
        nbrs = self.neighbors[node]
        if not nbrs:
            return None
        return nbrs[self.rng.integers(len(nbrs))]

    def spreader_calls(self, transmit: bool, model: str) -> bool:
        """A random spreader calls a random neighbor; True if any state changed."""
        caller = self.groups[SPREADER].pick(self.rng)
        callee = self.random_neighbor(caller)
        target = None if callee is None else self.state[callee]
        if transmit and target == IGNORANT:
            self.move(callee, SPREADER)
            return True
        if transmit or target in (None, IGNORANT):
            return False
        if model == "DK" and target == SPREADER:
            self.move(callee, STIFLER)  # DK: S + S -> R + R
        self.move(caller, STIFLER)
        return True

    def ignorant_calls(self) -> bool:
        """DK only: an ignorant calls a neighbor and learns from a spreader."""
        caller = self.groups[IGNORANT].pick(self.rng)
        callee = self.random_neighbor(caller)
        if callee is None or self.state[callee] != SPREADER:
            return False
        self.move(caller, SPREADER)
        return True

    def stifler_calls(self) -> bool:
        """DK only: a stifler calls a neighbor and stops a spreader."""
        caller = self.groups[STIFLER].pick(self.rng)
        callee = self.random_neighbor(caller)
        if callee is None or self.state[callee] != SPREADER:
            return False
        self.move(callee, STIFLER)
        return True


def simulate_network(
    params: ModelParams, graph: nx.Graph, *, k: int = 1, seed: int
) -> RunResult:
    """Run one trajectory on `graph` from k random spreaders until none is left.

    Initial spreaders are drawn among nodes with at least one neighbor:
    an isolated spreader could never meet anyone and would never stop.
    """
    n_people = graph.number_of_nodes()
    graph = nx.convert_node_labels_to_integers(graph)
    neighbors = [list(graph.neighbors(v)) for v in range(n_people)]
    connected = [v for v in range(n_people) if neighbors[v]]
    if n_people < 2:
        raise ValueError(f"graph must have >= 2 nodes, got {n_people}")
    if not 1 <= k <= len(connected):
        raise ValueError(f"k must be in [1, {len(connected)}] (non-isolated), got {k}")

    rng = np.random.default_rng(seed)
    spreaders = rng.choice(connected, size=k, replace=False).tolist()
    pop = _Population(neighbors, spreaders, rng)
    is_dk = params.model == "DK"
    beta, alpha = params.beta, params.alpha
    now = 0.0
    times = [0.0]
    history = [pop.counts()]

    while len(pop.groups[SPREADER]) > 0:
        n_i, n_s, n_r = pop.counts()
        # MT: only spreaders have clocks; DK: ignorants and stiflers call too
        rate_s = n_s * (beta + alpha)
        rate_i = n_i * beta if is_dk else 0.0
        rate_r = n_r * alpha if is_dk else 0.0
        total = rate_s + rate_i + rate_r
        now += rng.exponential(1 / total)
        pick = rng.random() * total
        if pick < rate_s:
            transmit = rng.random() * (beta + alpha) < beta
            changed = pop.spreader_calls(transmit, params.model)
        elif pick < rate_s + rate_i:
            changed = pop.ignorant_calls()
        else:
            changed = pop.stifler_calls()
        if changed:
            times.append(now)
            history.append(pop.counts())

    t = np.array(times)
    n_ignorants, n_spreaders, n_stiflers = np.array(history).T
    peak = int(np.argmax(n_spreaders))
    return RunResult(
        params=params,
        n_people=n_people,
        k=k,
        seed=seed,
        t=t,
        n_ignorants=n_ignorants,
        n_spreaders=n_spreaders,
        n_stiflers=n_stiflers,
        r_inf=n_stiflers[-1] / n_people,
        s_max=n_spreaders[peak] / n_people,
        t_peak=float(t[peak]),
        t_end=float(t[-1]),
    )
