"""Random braided grid mazes with two-way passages and terrain costs.

A recursive-backtracker spanning tree connects every cell; a ``braid``
fraction of the remaining interior walls is then removed so that several
routes exist and weighted and unweighted optima can differ. Weighted mazes
give each passage one terrain cost, the same in both directions.
"""

from types import MappingProxyType

import numpy as np

from .maze import Cell, Maze

TERRAIN = MappingProxyType({"floor": 1.0, "hill": 2.0, "mud": 3.0, "water": 5.0})
TERRAIN_P = (0.55, 0.2, 0.15, 0.1)
_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def generate_maze(size: int, rng: np.random.Generator, braid: float = 0.1,
                  weighted: bool = False, terrain_p=TERRAIN_P,
                  min_start_goal: int | None = None) -> Maze:
    """Draw one maze; the same rng state always gives the same maze.

    Start and goal are distinct cells at least ``min_start_goal`` apart in grid
    (Manhattan) distance, ``size`` by default. Every cell is reachable.
    """
    if type(size) is not int or size < 2:
        raise ValueError("size must be an integer of at least 2")
    if not 0 <= braid <= 1:
        raise ValueError("braid must be in [0, 1]")
    if len(terrain_p) != len(TERRAIN) or not np.isclose(sum(terrain_p), 1):
        raise ValueError("terrain_p needs one probability per terrain, summing to 1")
    n, cells = size, size * size
    seen = np.zeros(cells, bool)
    adjacent = [set() for _ in range(cells)]
    first = int(rng.integers(cells))
    stack, seen[first] = [first], True
    while stack:
        current = stack[-1]
        r, c = divmod(current, n)
        options = [(r + dr) * n + (c + dc) for dr, dc in _STEPS
                   if 0 <= r + dr < n and 0 <= c + dc < n and not seen[(r + dr) * n + (c + dc)]]
        if options:
            chosen = options[int(rng.integers(len(options)))]
            adjacent[current].add(chosen)
            adjacent[chosen].add(current)
            seen[chosen] = True
            stack.append(chosen)
        else:
            stack.pop()

    walls = [(i, i + 1) for i in range(cells) if i % n < n - 1 and i + 1 not in adjacent[i]]
    walls += [(i, i + n) for i in range(cells - n) if i + n not in adjacent[i]]
    for j in rng.choice(len(walls), size=int(round(braid * len(walls))), replace=False):
        a, b = walls[j]
        adjacent[a].add(b)
        adjacent[b].add(a)

    passages = sorted((a, b) for a in range(cells) for b in adjacent[a] if a < b)
    costs = (rng.choice(np.array(list(TERRAIN.values())), size=len(passages), p=terrain_p)
             if weighted else np.ones(len(passages)))

    min_distance = n if min_start_goal is None else min_start_goal
    while True:
        start, goal = (int(x) for x in rng.choice(cells, 2, replace=False))
        if abs(start // n - goal // n) + abs(start % n - goal % n) >= min_distance:
            break
    cell = lambda i: divmod(i, n)  # noqa: E731
    edges = []
    for (a, b), cost in zip(passages, costs):
        edges += [(cell(a), cell(b), float(cost)), (cell(b), cell(a), float(cost))]
    return Maze(n, edges, cell(start), cell(goal))


def is_weighted(maze: Maze) -> bool:
    """True if any passage costs other than 1."""
    return any(cost != 1 for _, _, cost in maze.edges())


def grid_distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
