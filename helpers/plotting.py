"""Reference visualizations, separate from the movement interface."""

import matplotlib.pyplot as plt

from .maze import Maze


def plot_maze(maze: Maze, path=(), ax=None, title="Maze"):
    """Draw walls, one-way arrows, nonunit costs, and an optional legal path.

    Orange arrows denote asymmetric passage directions (including differing
    reverse costs). Weight labels are movement costs, not PageRank weights.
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
            forward = maze.neighbors((r, c)).get(target)
            reverse = maze.neighbors(target).get((r, c))
            x, y = c + dc / 2, r + dr / 2
            if forward is None and reverse is None:
                ax.plot([x-.5*dr, x+.5*dr], [y-.5*dc, y+.5*dc],
                        color="black", linewidth=2)
            elif forward == reverse:
                if forward != 1:
                    ax.text(x, y-.12, f"{forward:g}", ha="center",
                            bbox={"facecolor": "white", "edgecolor": "none"})
            else:
                for u, v, cost in [((r, c), target, forward),
                                   (target, (r, c), reverse)]:
                    if cost is None:
                        continue
                    ur, uc = u
                    vr, vc = v
                    offset = .10 if forward is not None and reverse is not None else 0
                    xy1 = (uc*.65+vc*.35 + (vr-ur)*offset,
                           ur*.65+vr*.35 - (vc-uc)*offset)
                    xy2 = (uc*.35+vc*.65 + (vr-ur)*offset,
                           ur*.35+vr*.65 - (vc-uc)*offset)
                    ax.annotate("", xy=xy2, xytext=xy1,
                                arrowprops={"arrowstyle": "->", "color": "darkorange"})
                    if cost != 1:
                        ax.text(xy2[0]+.1, xy2[1]+.1, f"{cost:g}", fontsize=8)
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
