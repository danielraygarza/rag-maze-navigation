"""Full-graph PageRank and event-local spatial context.

This global graph-derived signal includes unexplored areas. Transition strength
is proportional to 1/movement cost, so cheap passages attract the random walk.
Ordinary PageRank uses no goal information or reference solution. Goal-biased
PageRank teleports to the goal; on the full maze it is an oracle (upper bound),
because it is computed from passages the agent has not seen.
"""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from types import MappingProxyType
from typing import Iterable

from .maze import Cell, DIRECTIONS, Maze, Observation

MODES = ("no_rag", "rag_outgoing_neighbors", "rag_visited_nodes",
         "rag_geometric_neighbors")
PERSONALIZATIONS = ("uniform", "goal")
FORK = "fork"  # schedule: at move 0 and wherever 2+ unvisited legal moves exist


@dataclass(frozen=True)
class PageRankConfig:
    damping: float = 0.85
    tolerance: float = 1e-12  # absolute L1 change across all cells
    max_iterations: int = 1000

    def __post_init__(self):
        if not isfinite(self.damping) or not 0 <= self.damping < 1:
            raise ValueError("damping must be finite and in [0, 1)")
        if not isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")


@dataclass(frozen=True)
class RetrievalRecord:
    cell: Cell
    score: float


@dataclass(frozen=True)
class PageRankMetadata:
    config: PageRankConfig
    graph_scope: str
    transition_weights: str
    personalization: str
    dangling_distribution: str
    node_count: int
    edge_count: int
    iterations: int
    residual_l1: float
    preparation_seconds: float


class PageRankIndex:
    """Prepared scores; selectors do not recompute PageRank.

    Immutable records are sorted by (row, column), never by score. The full
    score index is preparation infrastructure, not an agent observation.
    """

    def __init__(self, maze: Maze, scores: dict[Cell, float], metadata: PageRankMetadata):
        self._maze = maze
        self.scores = MappingProxyType(dict(scores))
        self.metadata = metadata

    def retrieve(self, mode: str, current: Cell,
                 visited: Iterable[Cell] = ()) -> tuple[RetrievalRecord, ...]:
        """Select this event's records only; visited always includes current."""
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode: {mode}")
        if current not in self.scores:
            raise ValueError("current cell must belong to the maze")
        if mode == "no_rag":
            return ()
        if mode == "rag_outgoing_neighbors":
            cells = set(self._maze.neighbors(current))
        elif mode == "rag_visited_nodes":
            cells = set(visited) | {current}
            if not cells <= self.scores.keys():
                raise ValueError("visited cells must belong to the maze")
        else:
            r, c = current
            cells = {(r + dr, c + dc) for dr, dc in DIRECTIONS.values()
                     if 0 <= r + dr < self._maze.size and 0 <= c + dc < self._maze.size}
        return tuple(RetrievalRecord(cell, self.scores[cell]) for cell in sorted(cells))


def compute_pagerank(maze: Maze, config: PageRankConfig = PageRankConfig(),
                     personalization: str = "uniform") -> PageRankIndex:
    """Power iteration with uniform start, teleportation, and dangling mass.

    personalization="uniform" teleports (and redistributes dangling mass) to
    all cells; "goal" sends both to the goal only (goal-biased PageRank).
    Goal-biased scores fall roughly geometrically with distance from the goal,
    so far cells are far below the absolute tolerance. For "goal" the
    iteration starts at the goal and also requires every nonzero score to
    change by at most ``tolerance`` relative to itself.

    Each outgoing edge has probability proportional to 1/cost (unit costs give
    1/outdegree). If a cell has zero-cost edges, they share its probability
    equally (the limit of 1/cost as cost -> 0). All size**2 cells are included, even isolated ones. Stop when the absolute
    L1 iterate change is <= tolerance; raise on nonconvergence. Preparation
    timing includes adjacency extraction, iteration, and score construction.
    """
    if personalization not in PERSONALIZATIONS:
        raise ValueError(f"unknown personalization: {personalization}")
    started = perf_counter()
    cells = maze.cells()
    outgoing = {u: tuple(sorted(maze.neighbors(u))) for u in cells}
    transition = {u: _inverse_cost_probabilities(maze.neighbors(u), outgoing[u])
                  for u in cells}
    n = len(cells)
    teleport = (dict.fromkeys(cells, 1.0 / n) if personalization == "uniform"
                else {u: float(u == maze.goal) for u in cells})
    scores = dict.fromkeys(cells, 1.0 / n) if personalization == "uniform" else dict(teleport)
    alpha = config.damping
    for iteration in range(1, config.max_iterations + 1):
        dangling_mass = sum(scores[u] for u in cells if not outgoing[u])
        share = 1 - alpha + alpha * dangling_mass
        updated = {u: share * teleport[u] for u in cells}
        for u in cells:
            for v, probability in transition[u]:
                updated[v] += alpha * scores[u] * probability
        residual = sum(abs(updated[u] - scores[u]) for u in cells)
        relative = (0.0 if personalization == "uniform" else
                    max(abs(updated[u] - scores[u]) / updated[u] for u in cells if updated[u] > 0))
        scores = updated
        if residual <= config.tolerance and relative <= config.tolerance:
            metadata = PageRankMetadata(
                config=config, graph_scope="full_directed_maze",
                transition_weights="inverse_movement_cost_zero_cost_edges_shared",
                personalization=("uniform_non_personalized" if personalization == "uniform"
                                 else "goal_teleport_oracle"),
                dangling_distribution=("uniform_all_cells" if personalization == "uniform"
                                       else "goal_cell"),
                node_count=n, edge_count=sum(map(len, outgoing.values())),
                iterations=iteration, residual_l1=residual,
                preparation_seconds=perf_counter() - started,
            )
            return PageRankIndex(maze, scores, metadata)
    raise RuntimeError(f"PageRank did not converge in {config.max_iterations} iterations")


def _inverse_cost_probabilities(costs, targets: tuple[Cell, ...]):
    """(target, probability) pairs in target order; empty for a dangling cell."""
    free = tuple(v for v in targets if costs[v] == 0)
    if free:
        return tuple((v, 1.0 / len(free)) for v in free)
    weights = {v: 1.0 / costs[v] for v in targets}
    total = sum(weights.values())
    return tuple((v, weights[v] / total) for v in targets)


class RetrievalSession:
    """Per-episode visited set and schedule; no retained retrieval records.

    Call retrieve after reset and after every step (valid or invalid), before
    the next action. Events occur at move counts 0, k, 2k, ... once per boundary,
    including a terminal observation if it falls on a boundary. With k=FORK,
    events occur at move 0 and after any move that reaches a cell with two or
    more unvisited legal neighbors (a real choice), from the session's own
    visited set and the observation's legal actions only. Call reset
    alongside Environment.reset. Missing intermediate moves are rejected to avoid silently
    losing visited cells or scheduled events.
    """

    def __init__(self, index: PageRankIndex, mode: str, k: int | str = 1):
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode: {mode}")
        if k != FORK and (type(k) is not int or k < 1):
            raise ValueError("k must be a positive integer or FORK")
        self.index, self.mode, self.k = index, mode, k
        self.reset()

    def reset(self) -> None:
        self._visited: set[Cell] = set()
        self._last_moves: int | None = None
        self._last_event: int | None = None

    def retrieve(self, observation: Observation) -> tuple[RetrievalRecord, ...]:
        moves = observation.moves
        if self._last_moves is None:
            if moves != 0:
                raise ValueError("start retrieval at reset, before the first action")
        elif moves < self._last_moves or moves > self._last_moves + 1:
            raise ValueError("observe every step and reset retrieval for each episode")
        if observation.position not in self.index.scores:
            raise ValueError("observation cell must belong to the indexed maze")
        self._visited.add(observation.position)
        self._last_moves = moves
        if not self._due(observation) or moves == self._last_event:
            return ()
        self._last_event = moves
        return self.index.retrieve(self.mode, observation.position, self._visited)

    def _due(self, observation: Observation) -> bool:
        if self.k != FORK:
            return observation.moves % self.k == 0
        if observation.moves == 0:
            return True
        r, c = observation.position
        unvisited = [(r + DIRECTIONS[a][0], c + DIRECTIONS[a][1])
                     for a in observation.legal_actions]
        return sum(cell not in self._visited for cell in unvisited) >= 2
