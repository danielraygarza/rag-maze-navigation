"""Deterministic, inspectable fixtures, not a held-out evaluation dataset."""

from .maze import Maze


def example_maze(weighted: bool = False) -> Maze:
    """Two routes: 2 moves along top row or 6 moves around the bottom.

    Weighted top edges cost 5 each, all others cost 1. Ordinary passages
    explicitly have opposite directed edges. The center cell is isolated.
    """
    top = 5.0 if weighted else 1.0
    passages = [
        ((0, 0), (0, 1), top), ((0, 1), (0, 2), top),
        ((0, 0), (1, 0), 1), ((1, 0), (2, 0), 1),
        ((2, 0), (2, 1), 1), ((2, 1), (2, 2), 1),
        ((2, 2), (1, 2), 1), ((1, 2), (0, 2), 1),
    ]
    edges = []
    for u, v, cost in passages:
        edges.extend([(u, v, cost), (v, u, cost)])
    return Maze(3, edges, start=(0, 0), goal=(0, 2))


def retrieval_maze() -> Maze:
    """At (1, 1), outgoing, visited, and geometric context sets differ.

    (0, 1) and (2, 1) are across walls from (1, 1); all passages are two-way.
    """
    passages = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (1, 2))]
    edges = [(u, v, 1) for a, b in passages for u, v in [(a, b), (b, a)]]
    return Maze(3, edges, start=(0, 0), goal=(2, 2))
