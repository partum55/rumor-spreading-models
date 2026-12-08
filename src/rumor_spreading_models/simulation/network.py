"""Agent-level rumor simulation on a contact graph.

Clocks per person from model_specification.md section 5 ("agent-based"),
with "a random person" replaced by "a random neighbor in the graph".
A call that does not match the rule (e.g. a spreader calls a spreader on the
transmission clock) changes nothing; such null events keep the process exact.
Every state change is also logged as an event, for animations.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.stochastic import RunResult

IGNORANT, SPREADER, STIFLER = 0, 1, 2
# event kinds: TELL target hears from source, SHRUG source stops after a talk,
# BOTH_STOP (DK) source and target stop, FORGET source stops alone
TELL, SHRUG, BOTH_STOP, FORGET = 0, 1, 2, 3

Event = tuple[int, int, int]  # (kind, source, target); target is -1 for FORGET


@dataclass(frozen=True)
class NetworkRun:
    """A network run with its event log, enough to replay who told whom."""

    result: RunResult
    initial_state: np.ndarray  # (n_people,) IGNORANT / SPREADER / STIFLER
    events: np.ndarray  # (n_events, 4): time, kind, source, target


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
        self,
        neighbors: list[list[int]],
        spreaders: list[int],
        stiflers: list[int],
        rng: np.random.Generator,
    ) -> None:
        self.neighbors = neighbors
        self.rng = rng
        self.state = np.full(len(neighbors), IGNORANT, dtype=np.int8)
        self.state[spreaders] = SPREADER
        self.state[stiflers] = STIFLER
        ignorants = np.flatnonzero(self.state == IGNORANT).tolist()
        self.groups = (_Members(ignorants), _Members(spreaders), _Members(stiflers))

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

    def spreader_calls(self, transmit: bool, model: str) -> Event | None:
        """A random spreader calls a random neighbor; the event if any state changed."""
        caller = self.groups[SPREADER].pick(self.rng)
        callee = self.random_neighbor(caller)
        target = None if callee is None else self.state[callee]
        if transmit and target == IGNORANT:
            self.move(callee, SPREADER)
            return TELL, caller, callee
        if transmit or target in (None, IGNORANT):
            return None
        self.move(caller, STIFLER)
        if model == "DK" and target == SPREADER:
            self.move(callee, STIFLER)  # DK: S + S -> R + R
            return BOTH_STOP, caller, callee
        return SHRUG, caller, callee

    def ignorant_calls(self) -> Event | None:
        """DK only: an ignorant calls a neighbor and learns from a spreader."""
        caller = self.groups[IGNORANT].pick(self.rng)
        callee = self.random_neighbor(caller)
        if callee is None or self.state[callee] != SPREADER:
            return None
        self.move(caller, SPREADER)
        return TELL, callee, caller

    def stifler_calls(self) -> Event | None:
        """DK only: a stifler calls a neighbor and stops a spreader."""
        caller = self.groups[STIFLER].pick(self.rng)
        callee = self.random_neighbor(caller)
        if callee is None or self.state[callee] != SPREADER:
            return None
        self.move(callee, STIFLER)
        return SHRUG, callee, caller

    def forget(self) -> Event:
        """A random spreader forgets the rumor without any meeting."""
        node = self.groups[SPREADER].pick(self.rng)
        self.move(node, STIFLER)
        return FORGET, node, -1


def replay(initial_state: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Node states after applying every event of a run to `initial_state`."""
    state = initial_state.copy()
    for _, kind, source, target in events:
        source, target = int(source), int(target)
        if kind == TELL:
            state[target] = SPREADER
            continue
        state[source] = STIFLER
        if kind == BOTH_STOP:
            state[target] = STIFLER
    return state


def simulate_network_events(
    params: ModelParams,
    graph: nx.Graph,
    *,
    k: int = 1,
    seed: int,
    p: float = 0.0,
    intervention: Intervention | None = None,
) -> NetworkRun:
    """Run one trajectory on `graph` from k random spreaders until none is left.

    Initial spreaders are drawn among nodes with at least one neighbor:
    an isolated spreader could never meet anyone and would never stop.
    p is the share of nodes that start as stiflers (prebunking). With an
    intervention, beta and alpha switch at t_c; rates are constant between
    events, so the clock moves to t_c and the waiting time is drawn again.
    """
    n_people = graph.number_of_nodes()
    graph = nx.convert_node_labels_to_integers(graph)
    neighbors = [list(graph.neighbors(v)) for v in range(n_people)]
    connected = [v for v in range(n_people) if neighbors[v]]
    if n_people < 2:
        raise ValueError(f"graph must have >= 2 nodes, got {n_people}")
    if not 1 <= k <= len(connected):
        raise ValueError(f"k must be in [1, {len(connected)}] (non-isolated), got {k}")
    if not 0 <= p < 1:
        raise ValueError(f"p must be in [0, 1), got {p}")
    n_prebunked = round(p * n_people)
    if k + n_prebunked > n_people:
        raise ValueError(f"k + p * n_people must be <= n_people, got p={p}, k={k}")

    rng = np.random.default_rng(seed)
    spreaders = rng.choice(connected, size=k, replace=False).tolist()
    stiflers: list[int] = []
    if n_prebunked > 0:  # drawn only then, so runs without prebunking keep their stream
        rest = np.setdiff1d(np.arange(n_people), spreaders)
        stiflers = rng.choice(rest, size=n_prebunked, replace=False).tolist()
    pop = _Population(neighbors, spreaders, stiflers, rng)
    initial_state = pop.state.copy()
    is_dk = params.model == "DK"
    beta, alpha, pending = params.beta, params.alpha, intervention
    now = 0.0
    times = [0.0]
    history = [pop.counts()]
    events = []

    while len(pop.groups[SPREADER]) > 0:
        n_i, n_s, n_r = pop.counts()
        # MT: only spreaders have clocks; DK: ignorants and stiflers call too
        rate_s = n_s * (beta + alpha)
        rate_i = n_i * beta if is_dk else 0.0
        rate_r = n_r * alpha if is_dk else 0.0
        rate_f = n_s * params.delta  # forgetting, no meeting needed
        total = rate_s + rate_i + rate_r + rate_f
        wait = rng.exponential(1 / total)
        if pending is not None and now + wait > pending.t_c:
            now, beta, alpha, pending = pending.t_c, pending.beta, pending.alpha, None
            continue
        now += wait
        pick = rng.random() * total
        if pick < rate_s:
            transmit = rng.random() * (beta + alpha) < beta
            event = pop.spreader_calls(transmit, params.model)
        elif pick < rate_s + rate_i:
            event = pop.ignorant_calls()
        elif pick < rate_s + rate_i + rate_r:
            event = pop.stifler_calls()
        else:
            event = pop.forget()
        if event is not None:
            times.append(now)
            history.append(pop.counts())
            events.append((now, *event))

    t = np.array(times)
    n_ignorants, n_spreaders, n_stiflers = np.array(history).T
    peak = int(np.argmax(n_spreaders))
    result = RunResult(
        params=params,
        n_people=n_people,
        k=k,
        seed=seed,
        t=t,
        n_ignorants=n_ignorants,
        n_spreaders=n_spreaders,
        n_stiflers=n_stiflers,
        r_inf=(n_stiflers[-1] - n_prebunked) / n_people,
        s_max=n_spreaders[peak] / n_people,
        t_peak=float(t[peak]),
        t_end=float(t[-1]),
        n_prebunked=n_prebunked,
        intervention=intervention,
    )
    return NetworkRun(result, initial_state, np.array(events).reshape(-1, 4))


def simulate_network(
    params: ModelParams,
    graph: nx.Graph,
    *,
    k: int = 1,
    seed: int,
    p: float = 0.0,
    intervention: Intervention | None = None,
) -> RunResult:
    """Like `simulate_network_events`, without the event log."""
    return simulate_network_events(
        params, graph, k=k, seed=seed, p=p, intervention=intervention
    ).result
