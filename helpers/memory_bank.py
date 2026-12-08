"""Lookup from TRAINING mazes (retrieval in the usual RAG sense; no test leak).

Memory bank: at every fork the agents met while solving training mazes, for
every option there:
  key   = what the agent could see: the 5x5 patch around it (visited cells and
          every wall/opening it knows about), plus the goal's direction and
          distance and the option's passage cost, all rotated so the option
          points "up";
  label = 1 if that move starts a cheapest route to the goal, else 0
          (reference costs from training mazes only).
At a fork in a new maze the agent finds the 25 most similar stored keys and
uses the share of good moves as its retrieved signal.

Similarity: raw distance between keys, or distance between embeddings from a
small numpy network (KEY_DIM -> 64 -> 32 -> 1) trained to predict the label.
"""

import numpy as np

from .agents import Knowledge, run_episode, train_agent
from .maze import Cell, DIRECTIONS

RADIUS = 2                      # patch radius -> 5x5
SIDE = 2 * RADIUS + 1
KEY_DIM = SIDE * SIDE * 5 + 4
GOAL_WEIGHT = 3.0               # goal features count more in raw distance
_STEPS = tuple(DIRECTIONS.values())
_ROTATE = {(-1, 0): lambda a, b: (a, b), (1, 0): lambda a, b: (-a, -b),
           (0, -1): lambda a, b: (b, -a), (0, 1): lambda a, b: (-b, a)}


def make_key(knowledge: Knowledge, current: Cell, option: Cell) -> np.ndarray:
    """Key for one option, built only from the agent's own knowledge."""
    rotate = _ROTATE[(option[0] - current[0], option[1] - current[1])]
    n, (r0, c0) = knowledge.size, current
    key = np.zeros(KEY_DIM)
    for dr in range(-RADIUS, RADIUS + 1):
        for dc in range(-RADIUS, RADIUS + 1):
            a, b = rotate(dr, dc)
            base = ((a + RADIUS) * SIDE + (b + RADIUS)) * 5
            r, c = r0 + dr, c0 + dc
            if not (0 <= r < n and 0 <= c < n):
                key[base:base + 5] = -1.0              # outside the maze
                continue
            key[base] = 1.0 if knowledge.visited((r, c)) else 0.0
            for step in _STEPS:
                slot = _STEPS.index(rotate(*step))
                key[base + 1 + slot] = knowledge.passage_state((r, c), (r + step[0], c + step[1]))
    gr, gc = knowledge.goal
    ga, gb = rotate(gr - r0, gc - c0)
    cost = knowledge.passages[current][option]
    key[-4:] = GOAL_WEIGHT * np.array([ga / n, gb / n, (abs(ga) + abs(gb)) / n, -(cost - 1) / 4])
    return key


def collect_bank(train_set, policies, rng):
    """Roll out each (weights, eps) policy on each training maze; store a key
    and label for every option at every fork."""
    keys, labels = [], []
    for item in train_set:
        dist = item["dist"]

        def observe(knowledge, current, candidates):
            for v in candidates:
                keys.append(make_key(knowledge, current, v))
                labels.append(float(np.isclose(knowledge.passages[current][v] + dist[v],
                                               dist[current])))

        for w, eps in policies:
            run_episode(item["maze"], w, "no_rag", 1, None, rng, eps=eps, observer=observe)
    return np.array(keys), np.array(labels)


class MLP:
    """KEY_DIM -> 64 -> 32 -> 1 with ReLU, sigmoid output, Adam; numpy only."""

    def __init__(self, d_in, rng, h1=64, h2=32):
        s = lambda a, b: rng.normal(0, np.sqrt(2 / a), (a, b))  # noqa: E731
        self.p = {"W1": s(d_in, h1), "b1": np.zeros(h1), "W2": s(h1, h2),
                  "b2": np.zeros(h2), "W3": s(h2, 1), "b3": np.zeros(1)}

    def embed(self, X):
        h1 = np.maximum(0, X @ self.p["W1"] + self.p["b1"])
        return np.maximum(0, h1 @ self.p["W2"] + self.p["b2"])

    def fit(self, X, y, rng, epochs=40, batch=256, rate=2e-3, l2=1e-4):
        p = self.p
        m_ = {k: np.zeros_like(v) for k, v in p.items()}
        v_ = {k: np.zeros_like(v) for k, v in p.items()}
        t = 0
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                b = order[s:s + batch]
                x, yy = X[b], y[b]
                z1 = x @ p["W1"] + p["b1"]; h1 = np.maximum(0, z1)
                z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(0, z2)
                out = 1 / (1 + np.exp(-(h2 @ p["W3"] + p["b3"])[:, 0]))
                g = ((out - yy) / len(b))[:, None]
                grads = {"W3": h2.T @ g, "b3": g.sum(0)}
                g2 = (g @ p["W3"].T) * (z2 > 0)
                grads["W2"], grads["b2"] = h1.T @ g2, g2.sum(0)
                g1 = (g2 @ p["W2"].T) * (z1 > 0)
                grads["W1"], grads["b1"] = x.T @ g1, g1.sum(0)
                t += 1
                for k in p:
                    gk = grads[k] + l2 * p[k]
                    m_[k] = 0.9 * m_[k] + 0.1 * gk
                    v_[k] = 0.999 * v_[k] + 0.001 * gk ** 2
                    p[k] -= rate * (m_[k] / (1 - 0.9 ** t)) / (np.sqrt(v_[k] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def predict(self, X):
        return 1 / (1 + np.exp(-(self.embed(X) @ self.p["W3"] + self.p["b3"])[:, 0]))


class KNNIndex:
    """Stored keys (or embeddings) and labels; fresh() gives a per-episode handle."""

    def __init__(self, keys, labels, mlp=None, k=25):
        self.mlp, self.k = mlp, k
        self.E = mlp.embed(keys) if mlp else keys
        self.sq = (self.E ** 2).sum(1)
        self.labels = labels

    def fresh(self):
        return KNNLookup(self)


class KNNLookup:
    """Per-episode handle; counts lookups."""

    def __init__(self, index):
        self.index, self.calls = index, 0

    def query(self, knowledge: Knowledge, current: Cell, candidates):
        self.calls += 1
        ix = self.index
        Q = np.array([make_key(knowledge, current, v) for v in candidates])
        if ix.mlp:
            Q = ix.mlp.embed(Q)
        d2 = ix.sq[None, :] - 2 * Q @ ix.E.T
        nearest = np.argpartition(d2, ix.k, axis=1)[:, :ix.k]
        return ix.labels[nearest].mean(1)


def build_knn(train_set, rng, learned: bool):
    """Bank (and network) from the first half of the training mazes; the
    scorer that uses the lookup is trained on the second half, so it never
    looks up its own maze. Returns (index over all training mazes, weights)."""
    half = len(train_set) // 2
    bank_set, fit_set = train_set[:half], train_set[half:]
    w_none = train_agent(train_set, "no_rag", 1, None, rng)
    keys, labels = collect_bank(bank_set, [(None, 0.0), (w_none, 0.3)], rng)
    mlp = MLP(KEY_DIM, rng).fit(keys, labels, rng) if learned else None
    index = KNNIndex(keys, labels, mlp)
    fit_items = [dict(item, knn=index) for item in fit_set]
    w = train_agent(fit_items, "knn", 1, "knn", rng)
    more_keys, more_labels = collect_bank(fit_set, [(None, 0.0), (w_none, 0.3)], rng)
    full = KNNIndex(np.vstack([keys, more_keys]), np.concatenate([labels, more_labels]), mlp)
    return full, w
