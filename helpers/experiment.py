"""Stage 3 evaluation: every agent on the same held-out test mazes.

Score = cost walked / optimal cost (1.00 = optimal). Each retrieval agent is
compared with the no-retrieval version of the same agent on the same mazes
(paired difference with a 95% interval). Training and test mazes are drawn
from separate stretches of one seeded generator, so they never overlap.
Reference searches see the full maze; agents see only observations.
"""

import csv
import os
import time

import numpy as np

from .agents import FEATURES, run_episode, train_agent
from .generation import generate_maze
from .mapping import FEATURES_MAP, run_map_episode, train_map_agent
from .memory_bank import build_knn
from .retrieval import FORK, compute_pagerank
from .solvers import bfs, cost_to_goal, dijkstra

SET_NUMBER = {"rag_outgoing_neighbors": (1, "out"), "rag_visited_nodes": (2, "visited"),
              "rag_geometric_neighbors": (3, "adjacent")}
DFS_REFERENCE = "No map, depth-first agent: No RAG (trained)"
MAP_REFERENCE = "Map agent (remembers what it has seen): No RAG (trained)"


def make_set(count: int, size: int, braid: float, weighted: bool, rng) -> list:
    """Mazes with their evaluator-only reference costs and PageRank indexes."""
    items = []
    for _ in range(count):
        maze = generate_maze(size, rng, braid=braid, weighted=weighted)
        items.append({"maze": maze, "dist": cost_to_goal(maze),
                      "pr_global": compute_pagerank(maze),
                      "pr_goal": compute_pagerank(maze, personalization="goal")})
    return items


def _schedule_label(k) -> str:
    return "at forks" if k == FORK else f"k={k}"


def conditions(intervals=(1, 3)) -> list:
    """(group, label, kind, settings); kind is dfs, knn, or map."""
    rows = [("No map, depth-first agent", "Random choices", "dfs", (None, "no_rag", 1, True)),
            ("No map, depth-first agent", "No RAG (trained)", "dfs", (None, "no_rag", 1, False))]
    for mode, (number, name) in SET_NUMBER.items():
        for k in intervals:
            rows.append(("Plain PageRank (no leak, no goal info)", f"Set {number} ({name}), k={k}",
                         "dfs", ("pr_global", mode, k, False)))
    rows.append(("Training-maze lookup (no leak)", "Raw similarity, at forks", "knn", False))
    rows.append(("Training-maze lookup (no leak)", "Learned embedding, at forks", "knn", True))
    group = "Map agent (remembers what it has seen)"
    rows += [(group, "No RAG (trained)", "map", (False, 1, "pagerank")),
             (group, "+ PageRank on own map, k=1", "map", (True, 1, "pagerank")),
             (group, "+ PageRank on own map, at forks", "map", (True, FORK, "pagerank")),
             (group, "+ shortest-path estimate on own map, k=1", "map", (True, 1, "distance")),
             (group, "+ shortest-path estimate on own map, at forks", "map",
              (True, FORK, "distance"))]
    for mode, (number, name) in SET_NUMBER.items():
        for k in tuple(intervals) + (FORK,):
            rows.append(("Leaky goal PageRank (oracle, upper bound)",
                         f"Set {number} ({name}), {_schedule_label(k)}", "dfs",
                         ("pr_goal", mode, k, False)))
    return rows


def _mean_ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def _run_condition(kind, settings, train_set, test_set, rng):
    if kind == "dfs":
        key, mode, k, random_policy = settings
        w = None if random_policy else train_agent(train_set, mode, k, key, rng)
        results = [run_episode(item["maze"], w, mode, k, item[key] if key else None, rng)
                   for item in test_set]
    elif kind == "knn":
        index, w = build_knn(train_set, rng, learned=settings)
        results = [run_episode(item["maze"], w, "knn", 1, index, rng) for item in test_set]
    else:
        use_pr, k, estimate = settings
        w = train_map_agent(train_set, use_pr, k, rng, estimate=estimate)
        results = [run_map_episode(item["maze"], w, use_pr, k, rng, estimate=estimate)
                   for item in test_set]
    return w, results


def run_experiment(size=20, braid=0.1, train=150, test=200, intervals=(1, 3), seed=0,
                   out="results", verbose=True) -> str:
    """Run every condition on unweighted and weighted mazes; write
    out/summary.md and out/results.csv; return the markdown summary."""
    os.makedirs(out, exist_ok=True)
    rows = []
    md = [f"# Results (n={size}x{size}, braid={braid}, train={train}, test={test}, seed={seed})\n",
          "Score = cost walked / optimal cost (1.00 = optimal, lower is better). "
          "Δ compares each agent with the no-RAG version of the same agent on the same mazes "
          "(negative = RAG helped). Lookups = retrieval events per maze.\n"]
    for weighted in (False, True):
        kind_name = "weighted" if weighted else "unweighted"
        rng = np.random.default_rng(seed + (1000 if weighted else 0))
        train_set = make_set(train, size, braid, weighted, rng)
        test_set = make_set(test, size, braid, weighted, rng)
        optimum = "dijkstra" if weighted else "bfs"
        reference = {"bfs": [bfs(i["maze"]) for i in test_set],
                     "dijkstra": [dijkstra(i["maze"]) for i in test_set]}
        best = np.array([r.cost for r in reference[optimum]])
        edges = np.mean([len(i["maze"].edges()) for i in test_set])
        md.append(f"\n## {kind_name.capitalize()} mazes\n")
        md.append(f"Optimal baseline: **{optimum.upper()}**. V={size * size}, mean directed edges "
                  f"E={edges:.0f}, mean optimal cost {best.mean():.1f}.\n")
        md.append("| Baseline (full map) | path cost | cost / optimal | nodes expanded | ms |\n"
                  "|---|---|---|---|---|")
        for name, results in reference.items():
            cost = np.array([r.cost for r in results])
            md.append(f"| {name} | {cost.mean():.1f} | {np.mean(cost / best):.3f} | "
                      f"{np.mean([r.expanded for r in results]):.0f} | "
                      f"{1000 * np.mean([r.runtime_seconds for r in results]):.2f} |")
        md.append("\n| Group | Agent | cost / optimal | Δ vs no-RAG (95% CI) | beats no-RAG | "
                  "moves | cells discovered | lookups |\n|---|---|---|---|---|---|---|---|")
        ratios, weights, last_group = {}, {}, None
        for group, label, kind, settings in conditions(intervals):
            started = time.time()
            w, results = _run_condition(kind, settings, train_set, test_set,
                                        np.random.default_rng(seed + 7))
            full = f"{group}: {label}"
            weights[full] = (kind, w)
            ratio = np.array([r.cost for r in results]) / best
            ratios[full] = ratio
            reference_name = MAP_REFERENCE if kind == "map" else DFS_REFERENCE
            mean, ci = _mean_ci(ratio)
            if full == reference_name:
                compare = "(reference) | | "
            elif reference_name not in ratios:
                compare = "— | — | "
            else:
                d, dci = _mean_ci(ratio - ratios[reference_name])
                compare = f"{d:+.2f} ± {dci:.2f} | {np.mean(ratio < ratios[reference_name] - 1e-9):.0%} | "
            md.append(f"| {group if group != last_group else ''} | {label} | {mean:.2f} ± {ci:.2f} | "
                      + compare + f"{np.mean([r.moves for r in results]):.0f} | "
                      f"{np.mean([r.discovered for r in results]):.0f} | "
                      f"{np.mean([r.lookups for r in results]):.0f} |")
            last_group = group
            for r, optimal in zip(results, best):
                rows.append({"maze": kind_name, "group": group, "agent": label, "moves": r.moves,
                             "cost": r.cost, "optimal_cost": optimal,
                             "discovered": r.discovered, "lookups": r.lookups})
            if verbose:
                print(f"{kind_name:10s} {full:75s} {mean:.2f}  ({time.time() - started:.0f}s)",
                      flush=True)
        md.append("\nLearned scorer weights. Depth-first agents: (" + ", ".join(FEATURES)
                  + "). Map agents: (" + ", ".join(FEATURES_MAP) + ").\n")
        for label, (kind, w) in weights.items():
            if w is not None:
                md.append(f"- {label}: " + ", ".join(f"{x:+.2f}" for x in w))
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return "\n".join(md)
