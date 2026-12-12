"""Online agents that act only through Environment observations and actions.

Both agents know the goal's coordinates and, in each cell they reach, the
legal moves and their costs (the Observation). They remember what they have
seen in a Knowledge record. Full-maze information (reference costs to the
goal) is used only to label training decisions, never to act.

Depth-first agent: explores one branch at a time and walks back to the last
fork at a dead end. At each cell a learned linear scorer orders the unvisited
legal moves. Retrieved context fills one feature ("pr_signal") of that scorer.

Contexts (``context``): the retrieval MODES of a RetrievalSession over a
PageRankIndex, or KNN for lookup from training mazes (see memory_bank.py).
"""

from dataclasses import dataclass, field
from math import hypot, log

import numpy as np

from .generation import grid_distance
from .maze import Cell, DIRECTIONS, Environment, Maze, Observation
from .retrieval import MODES, RetrievalSession

KNN = "knn"
CONTEXTS = MODES + (KNN,)
FEATURES = ("toward_goal", "passage_cost", "pr_signal", "pr_available")


def step_budget(maze: Maze) -> int:
    """Attempt budget no agent can need: at most V decisions, each walking at
    most V moves through known cells. Reaching it is reported as an error."""
    return (maze.size ** 2) ** 2


@dataclass
class Knowledge:
    """What an agent has observed: visited cells and their legal moves/costs."""

    size: int
    goal: Cell
    passages: dict = field(default_factory=dict)  # visited cell -> {neighbor: cost}

    def observe(self, observation: Observation) -> None:
        r, c = observation.position
        seen = {(r + DIRECTIONS[a][0], c + DIRECTIONS[a][1]): cost
                for a, cost in observation.action_costs}
        self.passages[observation.position] = dict(sorted(seen.items()))  # (row, column) order

    def visited(self, cell: Cell) -> bool:
        return cell in self.passages

    def passage_state(self, a: Cell, b: Cell) -> float:
        """1 open, -1 wall or outside, 0 not seen yet."""
        if not all(0 <= x < self.size for x in b):
            return -1.0
        if a in self.passages:
            return 1.0 if b in self.passages[a] else -1.0
        if b in self.passages:
            return 1.0 if a in self.passages[b] else -1.0
        return 0.0


@dataclass(frozen=True)
class EpisodeResult:
    moves: int
    cost: float
    discovered: int
    lookups: int
    trail: tuple[Cell, ...]


def step_toward(env: Environment, current: Cell, target: Cell) -> Observation:
    """Take the legal action that moves from current to an adjacent target."""
    delta = (target[0] - current[0], target[1] - current[1])
    action = next(a for a, d in DIRECTIONS.items() if d == delta)
    result = env.step(action)
    if not result.valid:
        raise RuntimeError("agent chose an illegal move")
    if result.observation.truncated:
        raise RuntimeError("step budget exhausted before reaching the goal")
    return result.observation


def _cos(d, g):
    norm = hypot(*g)
    return 0.0 if norm < 1e-12 else (d[0] * g[0] + d[1] * g[1]) / norm


def _visited_gradient(current: Cell, memory: dict, radius=6.0, ridge=1e-3):
    """Local weighted linear fit logPR ~ a + b_r*r + b_c*c over remembered cells."""
    if len(memory) < 3:
        return None
    r0, c0 = current
    points = np.array([(r, c, value) for (r, c), value in memory.items()], float)
    dr, dc = points[:, 0] - r0, points[:, 1] - c0
    weights = np.exp(-(np.abs(dr) + np.abs(dc)) / radius)
    X = np.stack([np.ones_like(dr), dr, dc], 1)
    A = X.T @ (X * weights[:, None]) + ridge * np.eye(3)
    coefficients = np.linalg.solve(A, X.T @ (weights * points[:, 2]))
    return coefficients[1], coefficients[2]


def features(current: Cell, candidates, costs, goal: Cell, memory: dict,
             context: str, size: int, knowledge=None, lookup=None):
    """Feature matrix, one row per candidate move (see FEATURES)."""
    F = np.zeros((len(candidates), len(FEATURES)))
    here = grid_distance(current, goal)
    for j, v in enumerate(candidates):
        F[j, 0] = here - grid_distance(v, goal)        # +1 toward goal, -1 away
        F[j, 1] = -(costs[v] - 1.0) / 4.0              # 0 = floor, -1 = water
    direction = lambda v: (v[0] - current[0], v[1] - current[1])  # noqa: E731
    if context == "rag_outgoing_neighbors":
        known = [memory[v] for v in candidates if v in memory]
        if known:
            reference = np.mean(known)
            for j, v in enumerate(candidates):
                if v in memory:
                    F[j, 2], F[j, 3] = memory[v] - reference, 1.0
    elif context == "rag_visited_nodes":
        gradient = _visited_gradient(current, memory)
        if gradient is not None:
            for j, v in enumerate(candidates):
                F[j, 2], F[j, 3] = _cos(direction(v), gradient), 1.0
    elif context == "rag_geometric_neighbors":
        r, c = current
        around = [(memory[(r + dr, c + dc)], (dr, dc)) for dr, dc in DIRECTIONS.values()
                  if (r + dr, c + dc) in memory]
        if len(around) >= 2:
            reference = np.mean([value for value, _ in around])
            gradient = (sum((value - reference) * d[0] for value, d in around),
                        sum((value - reference) * d[1] for value, d in around))
            for j, v in enumerate(candidates):
                F[j, 2], F[j, 3] = _cos(direction(v), gradient), 1.0
    elif context == KNN and len(candidates) >= 2:   # lookup only at a real choice
        values = lookup.query(knowledge, current, candidates)
        F[:, 2], F[:, 3] = values - values.mean(), 1.0
    return F


def run_episode(maze: Maze, weights=None, context: str = "no_rag", k=1, index=None,
                rng=None, eps: float = 0.0, record=None, dist=None,
                observer=None) -> EpisodeResult:
    """Depth-first agent from start to goal.

    weights=None picks uniformly at random among unvisited moves (random DFS).
    index: a PageRankIndex for the retrieval MODES, a KNNIndex for KNN.
    record/dist: append (features, best index) training decisions at forks,
    labelled with reference costs to the goal (training mazes only).
    observer(knowledge, cell, candidates) is called at every fork.
    """
    if context not in CONTEXTS:
        raise ValueError(f"unknown context: {context}")
    env = Environment(maze, max_steps=step_budget(maze))
    observation = env.reset()
    knowledge = Knowledge(maze.size, observation.goal)
    knowledge.observe(observation)
    lookup = index.fresh() if context == KNN else None
    session = (RetrievalSession(index, context, k)
               if context in MODES and context != "no_rag" else None)
    memory, lookups = {}, 0

    def remember(observation):
        nonlocal lookups
        if session is not None:
            records = session.retrieve(observation)
            if records:
                lookups += 1
                memory.update({r.cell: log(max(r.score, 1e-300)) for r in records})

    remember(observation)
    current, stack, trail = observation.position, [observation.position], [observation.position]
    while not observation.terminated:
        passages = knowledge.passages[current]
        candidates = [v for v in passages if not knowledge.visited(v)]
        if candidates:
            F = features(current, candidates, passages, knowledge.goal, memory,
                         context, maze.size, knowledge, lookup)
            if observer is not None and len(candidates) >= 2:
                observer(knowledge, current, candidates)
            if record is not None and len(candidates) >= 2:
                totals = np.array([passages[v] + dist[v] for v in candidates])
                if np.isclose(totals.min(), dist[current]):
                    record.append((F, int(totals.argmin())))
            if weights is None or (eps and rng.random() < eps):
                j = int(rng.integers(len(candidates)))
            else:
                j = int(np.argmax(F @ weights))
            target = candidates[j]
            stack.append(target)
        else:
            stack.pop()
            target = stack[-1]
        observation = step_toward(env, current, target)
        current = observation.position
        if not knowledge.visited(current):
            knowledge.observe(observation)
        trail.append(current)
        remember(observation)
    lookups += lookup.calls if lookup is not None else 0
    return EpisodeResult(observation.moves, observation.total_cost,
                         len(knowledge.passages), lookups, tuple(trail))


def train_scorer(decisions, l2=1e-3, iterations=800, rate=0.5):
    """Conditional logit (softmax over candidate moves) by gradient descent."""
    if not decisions:
        return np.zeros(len(FEATURES))
    M = max(len(F) for F, _ in decisions)
    G, D = len(decisions), decisions[0][0].shape[1]
    X = np.zeros((G, M, D))
    mask = np.zeros((G, M), bool)
    y = np.zeros(G, int)
    for g, (F, label) in enumerate(decisions):
        X[g, :len(F)], mask[g, :len(F)], y[g] = F, True, label
    w = np.zeros(D)
    for _ in range(iterations):
        s = np.where(mask, X @ w, -np.inf)
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        gradient = (np.einsum("gm,gmd->d", p, X) - X[np.arange(G), y].sum(0)) / G + l2 * w
        w -= rate * gradient
    return w


def train_agent(train_set, context: str, k, index_key, rng, rounds=2, eps=0.3):
    """Round 1: decisions from random-DFS rollouts. Later rounds (DAgger-style):
    roll out the current scorer with eps-random moves and add its decisions."""
    data, w = [], None
    for _ in range(rounds):
        for item in train_set:
            run_episode(item["maze"], w, context, k, item.get(index_key) if index_key else None,
                        rng, eps=eps if w is not None else 0.0, record=data, dist=item["dist"])
        w = train_scorer(data)
    return w
