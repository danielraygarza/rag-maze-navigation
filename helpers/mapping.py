"""Map agent: remembers what it has seen; optional goal-biased PageRank on its
OWN map (no leak).

The agent's frontier is every cell it has seen through a legal move but not
visited. At each decision it picks a frontier cell, walks there along the
cheapest route through visited cells, and decides again on arrival. A learned
linear scorer (trained like the depth-first agent) weighs:
  travel       - cost of walking from here to the frontier cell
  toward_goal  - minus the grid distance from that cell to the goal
  pr_signal    - log goal-biased PageRank of that cell on the agent's
                 optimistic map: seen walls and passage costs kept, unseen
                 passages assumed open with floor cost 1
  pr_available - 1 once that PageRank has been computed
use_pr=False zeros the last two features: the fair no-retrieval comparison.
PageRank is recomputed every k moves, or with k=FORK on arriving at a cell
that does not have exactly one unvisited legal move (a fork or dead end).

estimate="distance" replaces PageRank with a plain shortest-path estimate on
the same optimistic map (minus the cheapest cost from the cell to the goal),
with the same schedule and the same scorer: a control for whether PageRank
adds anything beyond distance to the goal.
"""

from heapq import heappop, heappush
from math import inf

import numpy as np

from .agents import EpisodeResult, Knowledge, step_budget, step_toward, train_scorer
from .generation import grid_distance
from .maze import Cell, Environment, Maze
from .retrieval import FORK

FEATURES_MAP = ("travel", "toward_goal", "pr_signal", "pr_available")
ESTIMATES = ("pagerank", "distance")


class MapPageRank:
    """Goal-biased PageRank over the agent's optimistic map, warm-started.

    Built from the grid shape and goal only; passages enter as they are seen.
    """

    def __init__(self, size: int, goal: Cell, damping: float = 0.85):
        n = size
        source, target = [], []
        for i in range(n * n):
            r, c = divmod(i, n)
            if c < n - 1:
                source += [i, i + 1]; target += [i + 1, i]
            if r < n - 1:
                source += [i, i + n]; target += [i + n, i]
        self.size, self.damping = n, damping
        self.source, self.target = np.array(source), np.array(target)
        self.known = np.zeros(len(source), bool)
        self.open = np.ones(len(source), bool)
        self.cost = np.ones(len(source))
        self._edges_at = [[] for _ in range(n * n)]
        for e, (u, v) in enumerate(zip(source, target)):
            self._edges_at[u].append(e); self._edges_at[v].append(e)
        self.teleport = np.zeros(n * n)
        self.teleport[goal[0] * n + goal[1]] = 1.0
        self.x = self.teleport.copy()
        self.iterations = 4 * n
        self.calls = 0

    def see(self, cell: Cell, passages: dict) -> None:
        """Record every grid edge at a newly visited cell (open + cost, or wall)."""
        n = self.size
        here = cell[0] * n + cell[1]
        for e in self._edges_at[here]:
            other = self.target[e] if self.source[e] == here else self.source[e]
            other_cell = divmod(int(other), n)
            self.known[e] = True
            self.open[e] = other_cell in passages
            self.cost[e] = passages.get(other_cell, 1.0)

    def compute(self) -> np.ndarray:
        """Log PageRank per cell index (row * size + column)."""
        self.calls += 1
        keep = ~self.known | self.open
        source, target = self.source[keep], self.target[keep]
        w = 1.0 / self.cost[keep]  # unseen passages: floor cost 1
        out = np.bincount(source, weights=w, minlength=len(self.x))
        probability = w / out[source]
        x = self.x
        for _ in range(self.iterations):
            x = (self.damping * np.bincount(target, weights=x[source] * probability,
                                            minlength=len(x))
                 + (1 - self.damping) * self.teleport)
        self.x = x
        return np.log(np.maximum(x, 1e-300))


class MapDistance(MapPageRank):
    """Shortest-path estimate on the same optimistic map as MapPageRank.

    compute() returns minus the cheapest cost from each cell to the goal
    (higher = closer), so it plugs into the scorer exactly like log PageRank.
    """

    def __init__(self, size: int, goal: Cell):
        super().__init__(size, goal)
        self.goal_index = goal[0] * size + goal[1]

    def compute(self) -> np.ndarray:
        self.calls += 1
        keep = ~self.known | self.open
        outgoing = [[] for _ in range(self.size ** 2)]
        for u, v, cost in zip(self.source[keep], self.target[keep], self.cost[keep]):
            outgoing[v].append((u, cost))  # search from the goal: reverse each edge
        distance = np.full(self.size ** 2, inf)
        distance[self.goal_index] = 0.0
        heap = [(0.0, self.goal_index)]
        while heap:
            d, v = heappop(heap)
            if d > distance[v]:
                continue
            for u, cost in outgoing[v]:
                if d + cost < distance[u]:
                    distance[u] = d + cost
                    heappush(heap, (d + cost, int(u)))
        return -distance


def _travel(knowledge: Knowledge, current: Cell):
    """Cheapest walking cost to every seen cell, moving only through visited
    cells (a frontier cell can be entered but not passed through)."""
    distance = {current: 0.0}
    heap = [(0.0, current)]
    while heap:
        d, u = heappop(heap)
        if d > distance[u] or not knowledge.visited(u):
            continue
        for v, cost in knowledge.passages[u].items():
            if d + cost < distance.get(v, inf):
                distance[v] = d + cost
                heappush(heap, (d + cost, v))
    return distance


def _route(knowledge: Knowledge, current: Cell, target: Cell) -> list:
    """Cheapest known route current -> target (cells after current)."""
    distance, parent = {current: 0.0}, {current: None}
    heap = [(0.0, current)]
    while heap:
        d, u = heappop(heap)
        if u == target:
            break
        if d > distance[u] or not knowledge.visited(u):
            continue
        for v, cost in knowledge.passages[u].items():
            if d + cost < distance.get(v, inf):
                distance[v], parent[v] = d + cost, u
                heappush(heap, (d + cost, v))
    route = [target]
    while parent[route[-1]] != current:
        route.append(parent[route[-1]])
    return route[::-1]


def run_map_episode(maze: Maze, weights=None, use_pr: bool = False, k=1, rng=None,
                    eps: float = 0.0, record=None, dist=None,
                    estimate: str = "pagerank") -> EpisodeResult:
    """Map agent from start to goal. weights=None chooses frontier cells at
    random. record/dist label training decisions (training mazes only).
    estimate picks the own-map signal used when use_pr is True."""
    if estimate not in ESTIMATES:
        raise ValueError(f"unknown estimate: {estimate}")
    env = Environment(maze, max_steps=step_budget(maze))
    observation = env.reset()
    n = maze.size
    knowledge = Knowledge(n, observation.goal)
    knowledge.observe(observation)
    pagerank = ((MapPageRank if estimate == "pagerank" else MapDistance)(n, observation.goal)
                if use_pr else None)
    if use_pr:
        pagerank.see(observation.position, knowledge.passages[observation.position])
    log_pr = pagerank.compute() if use_pr else None
    current, trail, plan = observation.position, [observation.position], []
    while not observation.terminated:
        if not plan:
            travel = _travel(knowledge, current)
            frontier = [v for v in travel if not knowledge.visited(v)]
            F = np.zeros((len(frontier), len(FEATURES_MAP)))
            for j, f in enumerate(frontier):
                F[j, 0] = -travel[f] / n
                F[j, 1] = -grid_distance(f, knowledge.goal) / n
                if log_pr is not None:
                    F[j, 2], F[j, 3] = log_pr[f[0] * n + f[1]], 1.0
            if log_pr is not None:
                F[:, 2] -= F[:, 2].max()
                F[:, 2] /= n
            if record is not None and len(frontier) >= 2:
                totals = np.array([travel[f] + dist[f] for f in frontier])
                record.append((F, int(totals.argmin())))
            if weights is None or (eps and rng.random() < eps):
                j = int(rng.integers(len(frontier)))
            else:
                j = int(np.argmax(F @ weights))
            plan = _route(knowledge, current, frontier[j])
        observation = step_toward(env, current, plan.pop(0))
        current = observation.position
        trail.append(current)
        if not knowledge.visited(current):
            knowledge.observe(observation)
            if use_pr:
                pagerank.see(current, knowledge.passages[current])
        if use_pr and not plan and _due(k, observation.moves, knowledge, current):
            log_pr = pagerank.compute()
    return EpisodeResult(observation.moves, observation.total_cost, len(knowledge.passages),
                         pagerank.calls if pagerank else 0, tuple(trail))


def _due(k, moves: int, knowledge: Knowledge, current: Cell) -> bool:
    if k == FORK:
        exits = sum(not knowledge.visited(v) for v in knowledge.passages[current])
        return exits != 1
    return moves % k == 0


def train_map_agent(train_set, use_pr: bool, k, rng, rounds=2, eps=0.3, estimate="pagerank"):
    data, w = [], None
    for _ in range(rounds):
        for item in train_set:
            run_map_episode(item["maze"], w, use_pr, k, rng, eps=eps if w is not None else 0.0,
                            record=data, dist=item["dist"], estimate=estimate)
        w = train_scorer(data)
    return w
