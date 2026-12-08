# Results (n=10x10, braid=0.1, train=30, test=40, seed=0)

Score = cost walked / optimal cost (1.00 = optimal, lower is better). Δ compares each agent with the no-RAG version of the same agent on the same mazes (negative = RAG helped). Lookups = retrieval events per maze.


## Unweighted mazes

Optimal baseline: **BFS**. V=100, mean directed edges E=214, mean optimal cost 18.3.

| Baseline (full map) | path cost | cost / optimal | nodes expanded | ms |
|---|---|---|---|---|
| bfs | 18.3 | 1.000 | 73 | 0.05 |
| dijkstra | 18.3 | 1.000 | 73 | 0.07 |

| Group | Agent | cost / optimal | Δ vs no-RAG (95% CI) | beats no-RAG | moves | cells discovered | lookups |
|---|---|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 4.31 ± 0.84 | — | — | 74 | 53 | 0 |
|  | No RAG (trained) | 2.53 ± 0.71 | (reference) | | 43 | 35 | 0 |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 2.44 ± 0.73 | -0.09 ± 0.32 | 52% | 41 | 34 | 42 |
|  | Set 1 (out), k=3 | 2.45 ± 0.73 | -0.07 ± 0.24 | 35% | 43 | 34 | 15 |
|  | Set 2 (visited), k=1 | 2.63 ± 0.77 | +0.11 ± 0.60 | 25% | 45 | 36 | 46 |
|  | Set 2 (visited), k=3 | 2.44 ± 0.70 | -0.09 ± 0.54 | 28% | 42 | 35 | 15 |
|  | Set 3 (adjacent), k=1 | 2.69 ± 0.77 | +0.17 ± 0.59 | 42% | 48 | 37 | 49 |
|  | Set 3 (adjacent), k=3 | 2.60 ± 0.74 | +0.07 ± 0.47 | 28% | 47 | 37 | 16 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 2.77 ± 0.77 | +0.25 ± 0.52 | 35% | 47 | 38 | 11 |
|  | Learned embedding, at forks | 2.38 ± 0.70 | -0.15 ± 0.55 | 45% | 42 | 34 | 10 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.29 ± 0.47 | (reference) | | 42 | 33 | 0 |
|  | + PageRank on own map, k=1 | 1.71 ± 0.22 | -0.58 ± 0.35 | 62% | 31 | 27 | 27 |
|  | + PageRank on own map, at forks | 1.74 ± 0.39 | -0.55 ± 0.26 | 68% | 31 | 28 | 11 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.00 ± 0.00 | -1.53 ± 0.71 | 88% | 18 | 19 | 19 |
|  | Set 1 (out), k=3 | 1.75 ± 0.38 | -0.77 ± 0.66 | 57% | 32 | 28 | 11 |
|  | Set 1 (out), at forks | 1.00 ± 0.00 | -1.53 ± 0.71 | 88% | 18 | 19 | 7 |
|  | Set 2 (visited), k=1 | 2.41 ± 0.70 | -0.12 ± 0.51 | 32% | 43 | 35 | 44 |
|  | Set 2 (visited), k=3 | 2.36 ± 0.69 | -0.16 ± 0.47 | 32% | 41 | 35 | 14 |
|  | Set 2 (visited), at forks | 2.41 ± 0.70 | -0.12 ± 0.51 | 32% | 43 | 35 | 10 |
|  | Set 3 (adjacent), k=1 | 1.63 ± 0.63 | -0.89 ± 0.95 | 80% | 29 | 25 | 30 |
|  | Set 3 (adjacent), k=3 | 2.00 ± 0.40 | -0.53 ± 0.74 | 42% | 37 | 31 | 13 |
|  | Set 3 (adjacent), at forks | 1.63 ± 0.63 | -0.89 ± 0.95 | 80% | 29 | 25 | 8 |

Learned scorer weights. Depth-first agents: (toward_goal, passage_cost, pr_signal, pr_available). Map agents: (travel, toward_goal, pr_signal, pr_available).

- No map, depth-first agent: No RAG (trained): +0.67, +0.00, +0.00, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=1: +0.72, +0.00, +2.59, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=3: +0.68, +0.00, +1.73, +0.40
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=1: +0.66, +0.00, -0.27, -0.00
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=3: +0.66, +0.00, -0.05, +0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=1: +0.69, +0.00, +0.33, -0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=3: +0.71, +0.00, +0.19, +0.00
- Training-maze lookup (no leak): Raw similarity, at forks: +0.64, +0.00, +0.35, +0.00
- Training-maze lookup (no leak): Learned embedding, at forks: +0.66, +0.00, +0.25, +0.00
- Map agent (remembers what it has seen): No RAG (trained): +1.55, +3.41, +0.00, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, k=1: +1.91, +0.56, +3.96, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, at forks: +1.78, +0.39, +4.00, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=1: +0.15, +0.00, +3.59, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=3: +0.68, +0.00, +3.54, +0.80
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), at forks: +0.15, +0.00, +3.59, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=1: +0.65, +0.00, +0.15, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=3: +0.61, +0.00, +0.13, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), at forks: +0.65, +0.00, +0.15, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=1: +0.22, +0.00, +2.34, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=3: +0.59, +0.00, +1.24, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), at forks: +0.22, +0.00, +2.34, -0.00

## Weighted mazes

Optimal baseline: **DIJKSTRA**. V=100, mean directed edges E=214, mean optimal cost 33.3.

| Baseline (full map) | path cost | cost / optimal | nodes expanded | ms |
|---|---|---|---|---|
| bfs | 35.0 | 1.046 | 70 | 0.04 |
| dijkstra | 33.3 | 1.000 | 69 | 0.06 |

| Group | Agent | cost / optimal | Δ vs no-RAG (95% CI) | beats no-RAG | moves | cells discovered | lookups |
|---|---|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 4.49 ± 0.90 | — | — | 73 | 54 | 0 |
|  | No RAG (trained) | 2.10 ± 0.52 | (reference) | | 38 | 32 | 0 |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 2.38 ± 0.58 | +0.28 ± 0.67 | 45% | 42 | 34 | 43 |
|  | Set 1 (out), k=3 | 2.09 ± 0.52 | -0.01 ± 0.11 | 18% | 38 | 32 | 13 |
|  | Set 2 (visited), k=1 | 2.27 ± 0.62 | +0.17 ± 0.52 | 25% | 41 | 33 | 42 |
|  | Set 2 (visited), k=3 | 1.85 ± 0.30 | -0.25 ± 0.44 | 12% | 35 | 30 | 12 |
|  | Set 3 (adjacent), k=1 | 2.21 ± 0.47 | +0.11 ± 0.40 | 28% | 41 | 33 | 42 |
|  | Set 3 (adjacent), k=3 | 2.17 ± 0.52 | +0.08 ± 0.17 | 20% | 40 | 33 | 14 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 1.85 ± 0.31 | -0.24 ± 0.43 | 22% | 34 | 30 | 9 |
|  | Learned embedding, at forks | 2.21 ± 0.54 | +0.11 ± 0.33 | 12% | 40 | 33 | 9 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.00 ± 0.48 | (reference) | | 37 | 30 | 0 |
|  | + PageRank on own map, k=1 | 1.76 ± 0.34 | -0.24 ± 0.26 | 48% | 32 | 27 | 27 |
|  | + PageRank on own map, at forks | 1.78 ± 0.34 | -0.23 ± 0.30 | 45% | 33 | 28 | 10 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.02 ± 0.02 | -1.07 ± 0.52 | 78% | 19 | 20 | 20 |
|  | Set 1 (out), k=3 | 1.92 ± 0.56 | -0.18 ± 0.36 | 52% | 36 | 29 | 13 |
|  | Set 1 (out), at forks | 1.02 ± 0.02 | -1.07 ± 0.52 | 78% | 19 | 20 | 7 |
|  | Set 2 (visited), k=1 | 2.12 ± 0.58 | +0.03 ± 0.46 | 30% | 38 | 31 | 39 |
|  | Set 2 (visited), k=3 | 1.94 ± 0.48 | -0.16 ± 0.25 | 28% | 36 | 30 | 13 |
|  | Set 2 (visited), at forks | 2.12 ± 0.58 | +0.03 ± 0.46 | 30% | 38 | 31 | 9 |
|  | Set 3 (adjacent), k=1 | 1.98 ± 0.95 | -0.12 ± 1.15 | 68% | 30 | 26 | 31 |
|  | Set 3 (adjacent), k=3 | 2.16 ± 0.54 | +0.06 ± 0.39 | 40% | 41 | 33 | 14 |
|  | Set 3 (adjacent), at forks | 1.98 ± 0.95 | -0.12 ± 1.15 | 68% | 30 | 26 | 8 |

Learned scorer weights. Depth-first agents: (toward_goal, passage_cost, pr_signal, pr_available). Map agents: (travel, toward_goal, pr_signal, pr_available).

- No map, depth-first agent: No RAG (trained): +0.65, +0.42, +0.00, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=1: +0.61, -0.09, +1.08, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=3: +0.68, +0.27, +0.74, -0.63
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=1: +0.65, +0.39, +0.06, -0.00
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=3: +0.64, +0.52, -0.05, -0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=1: +0.62, +0.54, +0.17, +0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=3: +0.70, +0.46, +0.16, -0.00
- Training-maze lookup (no leak): Raw similarity, at forks: +0.60, +0.69, -0.46, +0.00
- Training-maze lookup (no leak): Learned embedding, at forks: +0.65, +0.94, -0.08, -0.00
- Map agent (remembers what it has seen): No RAG (trained): +0.77, +4.13, +0.00, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, k=1: +0.93, +1.83, +3.12, -0.00
- Map agent (remembers what it has seen): + PageRank on own map, at forks: +0.94, +1.48, +3.49, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=1: +0.01, +0.25, +2.92, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=3: +0.57, +0.18, +3.09, -0.41
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), at forks: +0.01, +0.25, +2.92, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=1: +0.62, +0.83, +0.24, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=3: +0.56, +0.63, +0.27, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), at forks: +0.62, +0.83, +0.24, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=1: +0.31, -0.08, +2.09, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=3: +0.63, +0.52, +1.15, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), at forks: +0.31, -0.08, +2.09, +0.00
