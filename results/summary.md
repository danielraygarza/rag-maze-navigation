# Results (n=20x20, braid=0.1, train=150, test=200, seed=0)

Score = cost walked / optimal cost (1.00 = optimal, lower is better). Δ compares each agent with the no-RAG version of the same agent on the same mazes (negative = RAG helped). Lookups = retrieval events per maze.


## Unweighted mazes

Optimal baseline: **BFS**. V=400, mean directed edges E=870, mean optimal cost 40.4.

| Baseline (full map) | path cost | cost / optimal | nodes expanded | ms |
|---|---|---|---|---|
| bfs | 40.4 | 1.000 | 312 | 0.16 |
| dijkstra | 40.4 | 1.000 | 312 | 0.39 |

| Group | Agent | cost / optimal | Δ vs no-RAG (95% CI) | beats no-RAG | moves | cells discovered | lookups |
|---|---|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 8.78 ± 0.69 | — | — | 342 | 226 | 0 |
|  | No RAG (trained) | 3.70 ± 0.41 | (reference) | | 151 | 112 | 0 |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 4.17 ± 0.54 | +0.47 ± 0.64 | 44% | 164 | 120 | 165 |
|  | Set 1 (out), k=3 | 3.99 ± 0.47 | +0.29 ± 0.38 | 33% | 160 | 118 | 54 |
|  | Set 2 (visited), k=1 | 4.25 ± 0.54 | +0.54 ± 0.59 | 44% | 166 | 122 | 167 |
|  | Set 2 (visited), k=3 | 4.59 ± 0.63 | +0.89 ± 0.67 | 40% | 177 | 128 | 60 |
|  | Set 3 (adjacent), k=1 | 3.88 ± 0.49 | +0.17 ± 0.55 | 49% | 153 | 114 | 154 |
|  | Set 3 (adjacent), k=3 | 3.91 ± 0.49 | +0.21 ± 0.48 | 40% | 156 | 115 | 53 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 3.85 ± 0.50 | +0.14 ± 0.57 | 50% | 153 | 113 | 29 |
|  | Learned embedding, at forks | 3.74 ± 0.49 | +0.04 ± 0.58 | 49% | 149 | 111 | 29 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.57 ± 0.23 | (reference) | | 105 | 83 | 0 |
|  | + PageRank on own map, k=1 | 1.94 ± 0.09 | -0.63 ± 0.21 | 66% | 78 | 68 | 68 |
|  | + PageRank on own map, at forks | 1.97 ± 0.10 | -0.60 ± 0.21 | 64% | 79 | 70 | 24 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.00 ± 0.00 | -2.70 ± 0.41 | 99% | 40 | 41 | 41 |
|  | Set 1 (out), k=3 | 3.11 ± 0.42 | -0.59 ± 0.39 | 63% | 126 | 96 | 43 |
|  | Set 1 (out), at forks | 1.00 ± 0.00 | -2.70 ± 0.41 | 99% | 40 | 41 | 16 |
|  | Set 2 (visited), k=1 | 3.90 ± 0.51 | +0.20 ± 0.57 | 46% | 154 | 115 | 155 |
|  | Set 2 (visited), k=3 | 4.02 ± 0.54 | +0.31 ± 0.59 | 44% | 158 | 116 | 53 |
|  | Set 2 (visited), at forks | 3.90 ± 0.51 | +0.20 ± 0.57 | 46% | 154 | 115 | 29 |
|  | Set 3 (adjacent), k=1 | 2.29 ± 0.46 | -1.42 ± 0.63 | 80% | 91 | 72 | 92 |
|  | Set 3 (adjacent), k=3 | 4.33 ± 0.65 | +0.62 ± 0.67 | 52% | 168 | 118 | 57 |
|  | Set 3 (adjacent), at forks | 2.29 ± 0.46 | -1.42 ± 0.63 | 80% | 91 | 72 | 22 |

Learned scorer weights. Depth-first agents: (toward_goal, passage_cost, pr_signal, pr_available). Map agents: (travel, toward_goal, pr_signal, pr_available).

- No map, depth-first agent: No RAG (trained): +0.56, +0.00, +0.00, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=1: +0.60, +0.00, +2.30, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=3: +0.58, +0.00, +1.85, +0.28
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=1: +0.56, +0.00, +0.08, +0.00
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=3: +0.56, +0.00, +0.01, +0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=1: +0.58, +0.00, +0.32, -0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=3: +0.56, +0.00, +0.20, +0.00
- Training-maze lookup (no leak): Raw similarity, at forks: +0.50, +0.00, +0.56, +0.00
- Training-maze lookup (no leak): Learned embedding, at forks: +0.45, +0.00, +0.79, -0.00
- Map agent (remembers what it has seen): No RAG (trained): +2.93, +5.18, +0.00, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, k=1: +3.53, +1.61, +5.22, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, at forks: +3.46, +1.68, +5.08, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=1: +0.13, +0.00, +3.50, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=3: +0.52, +0.00, +3.18, +0.32
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), at forks: +0.13, +0.00, +3.50, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=1: +0.48, +0.00, +0.32, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=3: +0.49, +0.00, +0.31, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), at forks: +0.48, +0.00, +0.32, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=1: +0.20, +0.00, +2.14, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=3: +0.50, +0.00, +1.17, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), at forks: +0.20, +0.00, +2.14, +0.00

## Weighted mazes

Optimal baseline: **DIJKSTRA**. V=400, mean directed edges E=870, mean optimal cost 73.2.

| Baseline (full map) | path cost | cost / optimal | nodes expanded | ms |
|---|---|---|---|---|
| bfs | 76.6 | 1.046 | 314 | 0.16 |
| dijkstra | 73.2 | 1.000 | 311 | 0.30 |

| Group | Agent | cost / optimal | Δ vs no-RAG (95% CI) | beats no-RAG | moves | cells discovered | lookups |
|---|---|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 9.47 ± 0.82 | — | — | 344 | 227 | 0 |
|  | No RAG (trained) | 4.41 ± 0.51 | (reference) | | 174 | 126 | 0 |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 4.60 ± 0.58 | +0.18 ± 0.59 | 46% | 184 | 130 | 185 |
|  | Set 1 (out), k=3 | 4.60 ± 0.57 | +0.19 ± 0.28 | 41% | 182 | 130 | 61 |
|  | Set 2 (visited), k=1 | 4.46 ± 0.54 | +0.05 ± 0.46 | 38% | 178 | 126 | 179 |
|  | Set 2 (visited), k=3 | 4.70 ± 0.57 | +0.29 ± 0.48 | 41% | 186 | 131 | 63 |
|  | Set 3 (adjacent), k=1 | 4.33 ± 0.52 | -0.08 ± 0.48 | 47% | 172 | 124 | 173 |
|  | Set 3 (adjacent), k=3 | 4.45 ± 0.52 | +0.04 ± 0.39 | 43% | 175 | 126 | 59 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 4.27 ± 0.53 | -0.14 ± 0.42 | 38% | 170 | 122 | 31 |
|  | Learned embedding, at forks | 4.32 ± 0.51 | -0.09 ± 0.41 | 40% | 171 | 124 | 32 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.69 ± 0.24 | (reference) | | 113 | 87 | 0 |
|  | + PageRank on own map, k=1 | 2.01 ± 0.13 | -0.68 ± 0.20 | 68% | 83 | 69 | 69 |
|  | + PageRank on own map, at forks | 2.10 ± 0.13 | -0.59 ± 0.19 | 64% | 86 | 72 | 25 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.22 ± 0.21 | -3.19 ± 0.57 | 97% | 50 | 46 | 51 |
|  | Set 1 (out), k=3 | 3.49 ± 0.51 | -0.92 ± 0.53 | 69% | 139 | 102 | 47 |
|  | Set 1 (out), at forks | 1.22 ± 0.21 | -3.19 ± 0.57 | 97% | 50 | 46 | 17 |
|  | Set 2 (visited), k=1 | 4.21 ± 0.57 | -0.20 ± 0.59 | 49% | 164 | 119 | 165 |
|  | Set 2 (visited), k=3 | 4.10 ± 0.57 | -0.31 ± 0.59 | 50% | 158 | 116 | 53 |
|  | Set 2 (visited), at forks | 4.21 ± 0.57 | -0.20 ± 0.59 | 49% | 164 | 119 | 30 |
|  | Set 3 (adjacent), k=1 | 2.66 ± 0.54 | -1.75 ± 0.78 | 78% | 100 | 77 | 101 |
|  | Set 3 (adjacent), k=3 | 3.97 ± 0.51 | -0.44 ± 0.59 | 58% | 155 | 115 | 52 |
|  | Set 3 (adjacent), at forks | 2.66 ± 0.54 | -1.75 ± 0.78 | 78% | 100 | 77 | 24 |

Learned scorer weights. Depth-first agents: (toward_goal, passage_cost, pr_signal, pr_available). Map agents: (travel, toward_goal, pr_signal, pr_available).

- No map, depth-first agent: No RAG (trained): +0.54, +0.64, +0.00, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=1: +0.53, -0.07, +1.45, +0.00
- Plain PageRank (no leak, no goal info): Set 1 (out), k=3: +0.52, +0.41, +1.17, +0.31
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=1: +0.51, +0.58, +0.06, +0.00
- Plain PageRank (no leak, no goal info): Set 2 (visited), k=3: +0.52, +0.63, +0.00, +0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=1: +0.53, +0.31, +0.39, +0.00
- Plain PageRank (no leak, no goal info): Set 3 (adjacent), k=3: +0.51, +0.55, +0.20, +0.00
- Training-maze lookup (no leak): Raw similarity, at forks: +0.48, +0.60, +0.74, +0.00
- Training-maze lookup (no leak): Learned embedding, at forks: +0.43, +0.63, +0.79, -0.00
- Map agent (remembers what it has seen): No RAG (trained): +1.54, +5.24, +0.00, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, k=1: +1.80, +1.58, +5.16, +0.00
- Map agent (remembers what it has seen): + PageRank on own map, at forks: +1.79, +1.76, +5.01, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=1: +0.11, +1.74, +2.98, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), k=3: +0.48, +0.69, +2.63, +0.41
- Leaky goal PageRank (oracle, upper bound): Set 1 (out), at forks: +0.11, +1.74, +2.98, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=1: +0.43, +0.67, +0.29, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), k=3: +0.44, +0.65, +0.28, -0.00
- Leaky goal PageRank (oracle, upper bound): Set 2 (visited), at forks: +0.43, +0.67, +0.29, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=1: +0.24, +0.62, +1.96, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), k=3: +0.46, +0.58, +1.10, +0.00
- Leaky goal PageRank (oracle, upper bound): Set 3 (adjacent), at forks: +0.24, +0.62, +1.96, +0.00
