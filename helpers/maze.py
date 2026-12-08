"""Square two-way grid graphs and a local-observation movement environment.

Coordinates are (row, column), with row zero at the top. Solvers receive a
Maze; future agents should receive only Environment observations/actions.
"""

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Iterable

Cell = tuple[int, int]
Edge = tuple[Cell, Cell, float]
DIRECTIONS = MappingProxyType({
    "up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1),
})


class Maze:
    """Validated graph, including isolated cells. Missing edges are walls.

    Every passage is two-way with one movement cost: pass both (u, v, cost)
    and (v, u, cost). One-way edges and unequal reverse costs are rejected.
    Duplicate directed edges are rejected rather than silently overwritten.
    """

    def __init__(self, size: int, edges: Iterable[Edge], start: Cell, goal: Cell):
        if type(size) is not int or size < 1:
            raise ValueError("size must be a positive integer")
        self._size = size
        self._validate_cell(start)
        self._validate_cell(goal)
        self._start, self._goal = start, goal
        adjacency = {(r, c): {} for r in range(size) for c in range(size)}
        for source, target, cost in edges:
            self._validate_cell(source)
            self._validate_cell(target)
            if sum(abs(a - b) for a, b in zip(source, target)) != 1:
                raise ValueError("edges must join orthogonally adjacent cells")
            cost = float(cost)
            if not isfinite(cost) or cost < 0:
                raise ValueError("costs must be finite and nonnegative")
            if target in adjacency[source]:
                raise ValueError("duplicate directed edge")
            adjacency[source][target] = cost
        for source, neighbors in adjacency.items():
            for target, cost in neighbors.items():
                if adjacency[target].get(source) != cost:
                    raise ValueError("passages must be two-way with equal costs")
        self._adjacency = MappingProxyType({
            cell: MappingProxyType(neighbors) for cell, neighbors in adjacency.items()
        })

    @property
    def size(self) -> int:
        return self._size

    @property
    def start(self) -> Cell:
        return self._start

    @property
    def goal(self) -> Cell:
        return self._goal

    def _validate_cell(self, cell: Cell) -> None:
        if (not isinstance(cell, tuple) or len(cell) != 2
                or any(type(x) is not int or not 0 <= x < self.size for x in cell)):
            raise ValueError("cell must be an in-bounds (row, column) tuple")

    def cells(self) -> tuple[Cell, ...]:
        return tuple(self._adjacency)

    def neighbors(self, cell: Cell):
        """Read-only outgoing neighbor -> movement cost mapping."""
        return self._adjacency[cell]

    def edges(self) -> tuple[Edge, ...]:
        return tuple((u, v, cost) for u in self.cells()
                     for v, cost in self.neighbors(u).items())

    def legal_actions(self, cell: Cell) -> tuple[str, ...]:
        r, c = cell
        return tuple(action for action, (dr, dc) in DIRECTIONS.items()
                     if (r + dr, c + dc) in self.neighbors(cell))


@dataclass(frozen=True)
class Observation:
    """Local information only: no map, reference path, or optimum."""

    position: Cell
    goal: Cell
    size: int
    legal_actions: tuple[str, ...]
    action_costs: tuple[tuple[str, float], ...]
    attempts: int
    moves: int
    total_cost: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    valid: bool
    cost: float
    reason: str  # moved, invalid_action, goal, or step_limit


class Environment:
    """Attempts consume the budget; invalid actions never move or add cost.

    Reaching the goal terminates; exhausting max_steps truncates. Goal takes
    precedence on the last attempt. A dead end does not reveal unreachability.
    Calling step after either end condition raises RuntimeError.
    """

    def __init__(self, maze: Maze, max_steps: int = 100):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self._maze = maze
        self._max_steps = max_steps
        self.reset()

    def reset(self) -> Observation:
        self._position = self._maze.start
        self._attempts = self._moves = 0
        self._total_cost = 0.0
        self._terminated = self._position == self._maze.goal
        self._truncated = False
        return self.observe()

    def legal_actions(self) -> tuple[str, ...]:
        if self._terminated or self._truncated:
            return ()
        return self._maze.legal_actions(self._position)

    def observe(self) -> Observation:
        r, c = self._position
        actions = self.legal_actions()
        costs = tuple((a, self._maze.neighbors(self._position)[
            (r + DIRECTIONS[a][0], c + DIRECTIONS[a][1])]) for a in actions)
        return Observation(self._position, self._maze.goal, self._maze.size,
                           actions, costs, self._attempts, self._moves,
                           self._total_cost, self._terminated, self._truncated)

    def step(self, action: str) -> StepResult:
        if self._terminated or self._truncated:
            raise RuntimeError("episode ended; call reset before stepping")
        valid = action in self.legal_actions()
        self._attempts += 1
        cost = 0.0
        if valid:
            dr, dc = DIRECTIONS[action]
            target = (self._position[0] + dr, self._position[1] + dc)
            cost = self._maze.neighbors(self._position)[target]
            self._position = target
            self._moves += 1
            self._total_cost += cost
        self._terminated = self._position == self._maze.goal
        self._truncated = not self._terminated and self._attempts >= self._max_steps
        reason = "moved" if valid else "invalid_action"
        if self._terminated:
            reason = "goal"
        elif self._truncated:
            reason = "step_limit"
        return StepResult(self.observe(), valid, cost, reason)
