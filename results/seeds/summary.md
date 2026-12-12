# Results across seeds 0–4 (20×20, 10% loops, 150 training / 200 test mazes per seed)

Score = cost walked ÷ optimal cost. Pooled = all 1,000 test mazes (5 seeds × 200). Δ = paired difference against the same agent without retrieval, pooled, with a 95% interval. Seeds better = number of seeds (of 5) whose own 95% interval for Δ is entirely below zero.


## Unweighted

| Group | Agent | per-seed means | pooled | Δ pooled (95% CI) | seeds better |
|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 8.78 / 7.98 / 8.39 / 9.12 / 8.67 | 8.59 | — |  |
|  | No RAG (trained) | 3.70 / 4.31 / 4.22 / 4.31 / 3.87 | 4.08 | (reference) |  |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 4.17 / 4.69 / 3.87 / 4.44 / 4.74 | 4.38 | +0.30 ± 0.29 | 0 |
|  | Set 1 (out), k=3 | 3.99 / 4.15 / 4.63 / 4.41 / 3.96 | 4.23 | +0.14 ± 0.20 | 0 |
|  | Set 2 (visited), k=1 | 4.25 / 4.57 / 4.21 / 4.18 / 4.39 | 4.32 | +0.24 ± 0.27 | 0 |
|  | Set 2 (visited), k=3 | 4.59 / 4.44 / 5.07 / 4.84 / 4.43 | 4.67 | +0.59 ± 0.28 | 0 |
|  | Set 3 (adjacent), k=1 | 3.88 / 4.24 / 3.65 / 4.39 / 4.47 | 4.13 | +0.04 ± 0.28 | 0 |
|  | Set 3 (adjacent), k=3 | 3.91 / 4.05 / 3.96 / 4.36 / 4.20 | 4.10 | +0.01 ± 0.22 | 0 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 3.85 / 4.22 / 4.12 / 4.03 / 4.20 | 4.08 | +0.00 ± 0.26 | 0 |
|  | Learned embedding, at forks | 3.74 / 4.12 / 4.02 / 3.81 / 3.60 | 3.86 | -0.22 ± 0.26 | 0 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.57 / 2.48 / 2.64 / 2.53 / 2.59 | 2.56 | (reference) |  |
|  | + PageRank on own map, k=1 | 1.94 / 2.03 / 1.98 / 1.95 / 1.96 | 1.97 | -0.59 ± 0.09 | 5 |
|  | + PageRank on own map, at forks | 1.97 / 2.06 / 2.04 / 1.95 / 2.04 | 2.01 | -0.55 ± 0.09 | 5 |
|  | + shortest-path estimate on own map, k=1 | 1.98 / 1.96 / 1.95 / 2.01 / 2.01 | 1.98 | -0.58 ± 0.07 | 5 |
|  | + shortest-path estimate on own map, at forks | 2.00 / 2.07 / 2.03 / 2.00 / 2.07 | 2.03 | -0.53 ± 0.07 | 5 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 1.00 | -3.08 ± 0.22 | 5 |
|  | Set 1 (out), k=3 | 3.11 / 3.11 / 3.42 / 3.32 / 3.38 | 3.27 | -0.81 ± 0.20 | 5 |
|  | Set 1 (out), at forks | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 1.00 | -3.08 ± 0.22 | 5 |
|  | Set 2 (visited), k=1 | 3.90 / 3.87 / 3.87 / 4.10 / 4.04 | 3.96 | -0.13 ± 0.26 | 0 |
|  | Set 2 (visited), k=3 | 4.02 / 3.65 / 4.00 / 4.01 / 4.04 | 3.94 | -0.14 ± 0.26 | 1 |
|  | Set 2 (visited), at forks | 3.90 / 3.87 / 3.87 / 4.10 / 4.04 | 3.96 | -0.13 ± 0.26 | 0 |
|  | Set 3 (adjacent), k=1 | 2.29 / 2.27 / 2.67 / 2.34 / 2.10 | 2.33 | -1.75 ± 0.31 | 5 |
|  | Set 3 (adjacent), k=3 | 4.33 / 3.73 / 3.66 / 3.89 / 3.23 | 3.77 | -0.32 ± 0.28 | 2 |
|  | Set 3 (adjacent), at forks | 2.29 / 2.27 / 2.67 / 2.34 / 2.10 | 2.33 | -1.75 ± 0.31 | 5 |

Own-map PageRank vs shortest-path estimate (paired, pooled; negative = PageRank better):

- k=1: PageRank 1.97 vs shortest-path 1.98; difference -0.01 ± 0.05; PageRank lower in 3 of 5 seeds
- at forks: PageRank 2.01 vs shortest-path 2.03; difference -0.02 ± 0.05; PageRank lower in 4 of 5 seeds

## Weighted

| Group | Agent | per-seed means | pooled | Δ pooled (95% CI) | seeds better |
|---|---|---|---|---|---|
| No map, depth-first agent | Random choices | 9.47 / 8.23 / 9.17 / 8.92 / 8.92 | 8.94 | — |  |
|  | No RAG (trained) | 4.41 / 4.47 / 4.29 / 4.62 / 3.82 | 4.32 | (reference) |  |
| Plain PageRank (no leak, no goal info) | Set 1 (out), k=1 | 4.60 / 4.45 / 5.01 / 5.64 / 4.54 | 4.85 | +0.53 ± 0.30 | 0 |
|  | Set 1 (out), k=3 | 4.60 / 4.55 / 4.36 / 5.22 / 4.26 | 4.60 | +0.27 ± 0.18 | 0 |
|  | Set 2 (visited), k=1 | 4.46 / 4.43 / 4.74 / 4.54 / 4.04 | 4.44 | +0.12 ± 0.21 | 0 |
|  | Set 2 (visited), k=3 | 4.70 / 4.23 / 4.64 / 4.67 / 3.83 | 4.42 | +0.09 ± 0.21 | 0 |
|  | Set 3 (adjacent), k=1 | 4.33 / 4.40 / 4.58 / 4.63 / 4.23 | 4.43 | +0.11 ± 0.26 | 0 |
|  | Set 3 (adjacent), k=3 | 4.45 / 4.32 / 4.44 / 4.47 / 4.21 | 4.38 | +0.06 ± 0.21 | 0 |
| Training-maze lookup (no leak) | Raw similarity, at forks | 4.27 / 3.95 / 4.63 / 4.33 / 4.08 | 4.25 | -0.07 ± 0.23 | 1 |
|  | Learned embedding, at forks | 4.32 / 4.18 / 4.55 / 4.32 / 3.87 | 4.25 | -0.07 ± 0.21 | 0 |
| Map agent (remembers what it has seen) | No RAG (trained) | 2.69 / 2.82 / 2.82 / 2.52 / 2.64 | 2.70 | (reference) |  |
|  | + PageRank on own map, k=1 | 2.01 / 1.98 / 2.05 / 2.02 / 2.01 | 2.02 | -0.68 ± 0.09 | 5 |
|  | + PageRank on own map, at forks | 2.10 / 2.07 / 2.08 / 2.03 / 2.07 | 2.07 | -0.63 ± 0.09 | 5 |
|  | + shortest-path estimate on own map, k=1 | 2.12 / 2.14 / 2.16 / 2.02 / 2.02 | 2.09 | -0.61 ± 0.08 | 5 |
|  | + shortest-path estimate on own map, at forks | 2.23 / 2.22 / 2.26 / 2.14 / 2.07 | 2.19 | -0.51 ± 0.08 | 5 |
| Leaky goal PageRank (oracle, upper bound) | Set 1 (out), k=1 | 1.22 / 1.02 / 1.02 / 1.08 / 1.03 | 1.07 | -3.25 ± 0.25 | 5 |
|  | Set 1 (out), k=3 | 3.49 / 3.29 / 3.66 / 3.39 / 3.07 | 3.38 | -0.94 ± 0.23 | 5 |
|  | Set 1 (out), at forks | 1.22 / 1.02 / 1.02 / 1.08 / 1.03 | 1.07 | -3.25 ± 0.25 | 5 |
|  | Set 2 (visited), k=1 | 4.21 / 3.94 / 4.16 / 4.10 / 3.86 | 4.05 | -0.27 ± 0.23 | 1 |
|  | Set 2 (visited), k=3 | 4.10 / 3.95 / 4.21 / 4.01 / 3.81 | 4.02 | -0.31 ± 0.23 | 2 |
|  | Set 2 (visited), at forks | 4.21 / 3.94 / 4.16 / 4.10 / 3.86 | 4.05 | -0.27 ± 0.23 | 1 |
|  | Set 3 (adjacent), k=1 | 2.66 / 2.44 / 2.48 / 3.03 / 2.83 | 2.69 | -1.63 ± 0.34 | 5 |
|  | Set 3 (adjacent), k=3 | 3.97 / 3.91 / 3.97 / 4.62 / 4.02 | 4.10 | -0.22 ± 0.29 | 0 |
|  | Set 3 (adjacent), at forks | 2.66 / 2.44 / 2.48 / 3.03 / 2.83 | 2.69 | -1.63 ± 0.34 | 5 |

Own-map PageRank vs shortest-path estimate (paired, pooled; negative = PageRank better):

- k=1: PageRank 2.02 vs shortest-path 2.09; difference -0.08 ± 0.04; PageRank lower in 4 of 5 seeds
- at forks: PageRank 2.07 vs shortest-path 2.19; difference -0.12 ± 0.04; PageRank lower in 5 of 5 seeds
