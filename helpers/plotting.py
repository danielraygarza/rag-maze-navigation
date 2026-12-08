"""Reference visualizations, separate from the movement interface."""

import matplotlib.pyplot as plt

from .maze import Maze


def plot_maze(maze: Maze, path=(), ax=None, title="Maze"):
    """Draw walls, nonunit costs, and an optional legal path.

    Passages are two-way with one cost (Maze enforces this). Weight labels are
    movement costs, not PageRank weights.
    """
    path = tuple(path)
    if any(v not in maze.neighbors(u) for u, v in zip(path, path[1:])):
        raise ValueError("path includes an illegal move")
    if any(cell not in maze.cells() for cell in path):
        raise ValueError("path includes an out-of-bounds cell")
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    n = maze.size
    ax.plot([-.5, n-.5, n-.5, -.5, -.5],
            [-.5, -.5, n-.5, n-.5, -.5], color="black", linewidth=2)
    for r, c in maze.cells():
        for dr, dc in [(0, 1), (1, 0)]:
            target = (r + dr, c + dc)
            if target not in maze.cells():
                continue
            cost = maze.neighbors((r, c)).get(target)
            x, y = c + dc / 2, r + dr / 2
            if cost is None:
                ax.plot([x-.5*dr, x+.5*dr], [y-.5*dc, y+.5*dc],
                        color="black", linewidth=2)
            elif cost != 1:
                ax.text(x, y-.12, f"{cost:g}", ha="center",
                        bbox={"facecolor": "white", "edgecolor": "none"})
    if path:
        ax.plot([c for r, c in path], [r for r, c in path],
                "o-", color="royalblue", alpha=.65, label="Reference path")
    for cell, label, color in [(maze.start, "S", "green"), (maze.goal, "G", "crimson")]:
        r, c = cell
        ax.text(c, r, label, color=color, weight="bold", ha="center", va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})
    ax.set(xlim=(-.6, n-.4), ylim=(n-.4, -.6), aspect="equal",
           xticks=range(n), yticks=range(n), xlabel="Column", ylabel="Row", title=title)
    return ax
