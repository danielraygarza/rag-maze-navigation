"""Full-graph reference searches; never part of an agent observation."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf
from time import perf_counter

from .maze import Cell, Maze


@dataclass(frozen=True)
class SearchResult:
    path: tuple[Cell, ...]  # includes both endpoints; empty if unreachable
    cost: float            # infinity if unreachable
    runtime_seconds: float
    expanded: int          # nodes removed for processing, including the goal

    @property
    def found(self) -> bool:
        return bool(self.path)

    @property
    def moves(self) -> int | None:
        return len(self.path) - 1 if self.found else None


def _reconstruct(parent: dict, goal: Cell) -> tuple[Cell, ...]:
    if goal not in parent:
        return ()
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return tuple(reversed(path))


def bfs(maze: Maze) -> SearchResult:
    """Shortest number of moves on unit-cost graphs; reject weighted input.

    Timing includes validation, search, and path reconstruction, excluding
    maze creation and plotting. O(V + E) time, O(V) search storage.
    """
    started = perf_counter()
    if any(cost != 1 for _, _, cost in maze.edges()):
        raise ValueError("BFS requires unit edge costs; use Dijkstra")
    queue = deque([maze.start])
    parent = {maze.start: None}
    expanded = 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == maze.goal:
            break
        for neighbor in maze.neighbors(cell):
            if neighbor not in parent:
                parent[neighbor] = cell
                queue.append(neighbor)
    path = _reconstruct(parent, maze.goal)
    cost = float(len(path) - 1) if path else inf
    return SearchResult(path, cost, perf_counter() - started, expanded)


def dijkstra(maze: Maze) -> SearchResult:
    """Binary-heap shortest cost search on nonnegative finite edge costs.

    Timing includes search and reconstruction, excluding maze construction.
    Stale heap entries are skipped. Strict improvement handles zero-cost cycles.
    O((V + E) log V) time on these bounded-degree grids.
    """
    started = perf_counter()
    distance = {maze.start: 0.0}
    parent = {maze.start: None}
    heap = [(0.0, maze.start)]
    expanded = 0
    while heap:
        cost, cell = heappop(heap)
        if cost != distance[cell]:
            continue
        expanded += 1
        if cell == maze.goal:
            break
        for neighbor, edge_cost in maze.neighbors(cell).items():
            candidate = cost + edge_cost
            if candidate < distance.get(neighbor, inf):
                distance[neighbor] = candidate
                parent[neighbor] = cell
                heappush(heap, (candidate, neighbor))
    path = _reconstruct(parent, maze.goal)
    return SearchResult(path, distance.get(maze.goal, inf),
                        perf_counter() - started, expanded)
