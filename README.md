# rag-maze-navigation

## Retrieval context sets

At each retrieval event the agent receives PageRank scores for one set of cells
around it (`helpers/retrieval.py`, `MODES`). The results tables number them 1-3:

| Set | Mode | Cells retrieved |
|---|---|---|
| 1 (out) | `rag_outgoing_neighbors` | Open neighbours of the current cell: the cells it can move to. |
| 2 (visited) | `rag_visited_nodes` | Every cell visited so far in the episode, including the current one. |
| 3 (adjacent) | `rag_geometric_neighbors` | All four grid neighbours, walls included, so it also returns cells on the other side of a wall. |

`no_rag` retrieves nothing and is the comparison for each agent. Because every
passage is two-way, sets 1 and 3 differ only in the walled neighbours.
Retrieval happens every `k` executed moves, or with `k=FORK` only where the
agent has two or more unvisited moves to choose from.
