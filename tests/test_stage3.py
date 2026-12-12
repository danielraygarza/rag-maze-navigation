"""Stage 3 checks: generator, agents, no-leak behavior, schedules, experiment.

Requires numpy. Run with python -m unittest -v.
"""

from math import isfinite
import os
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from helpers.agents import CONTEXTS, KNN, run_episode, train_scorer
from helpers.examples import example_maze
from helpers.experiment import conditions, make_set, run_experiment
from helpers.generation import TERRAIN, generate_maze
from helpers.mapping import run_map_episode
from helpers.maze import Environment, Maze
from helpers.memory_bank import KEY_DIM, build_knn
from helpers.retrieval import FORK, RetrievalSession, compute_pagerank
from helpers.solvers import cost_to_goal, dijkstra


def passages(maze):
    return {(u, v) for u, v, _ in maze.edges() if u < v}


def open_wall(maze, a, b, cost=1.0):
    """Same maze plus one extra two-way passage a <-> b."""
    edges = list(maze.edges()) + [(a, b, cost), (b, a, cost)]
    return Maze(maze.size, edges, maze.start, maze.goal)


class GeneratorTests(unittest.TestCase):
    def test_connected_braided_two_way_and_seeded(self):
        for weighted in [False, True]:
            for seed in range(5):
                maze = generate_maze(8, np.random.default_rng(seed), weighted=weighted)
                again = generate_maze(8, np.random.default_rng(seed), weighted=weighted)
                self.assertEqual(maze.edges(), again.edges())
                self.assertTrue(all(isfinite(d) for d in cost_to_goal(maze).values()))
                self.assertGreater(len(passages(maze)), 8 * 8 - 1)  # tree plus loops
                start, goal = maze.start, maze.goal
                self.assertGreaterEqual(abs(start[0] - goal[0]) + abs(start[1] - goal[1]), 8)
                costs = {cost for _, _, cost in maze.edges()}
                self.assertTrue(costs <= set(TERRAIN.values()))
                if not weighted:
                    self.assertEqual(costs, {1.0})

    def test_cost_to_goal_matches_dijkstra(self):
        rng = np.random.default_rng(1)
        for _ in range(5):
            maze = generate_maze(7, rng, weighted=True)
            self.assertAlmostEqual(cost_to_goal(maze)[maze.start], dijkstra(maze).cost)

    def test_validation(self):
        for kwargs in [{"size": 1}, {"size": 2.5}, {"braid": 2}, {"terrain_p": (1, 0)}]:
            with self.assertRaises(ValueError):
                generate_maze(**({"size": 5, "rng": np.random.default_rng(0)} | kwargs))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.items = make_set(3, 7, 0.1, True, self.rng)

    def assert_walk(self, maze, result):
        trail = result.trail
        self.assertEqual((trail[0], trail[-1]), (maze.start, maze.goal))
        self.assertEqual(result.moves, len(trail) - 1)
        self.assertAlmostEqual(result.cost, sum(maze.neighbors(u)[v] for u, v in zip(trail, trail[1:])))
        self.assertEqual(result.discovered, len(set(trail)))

    def test_every_context_reaches_goal_with_legal_moves(self):
        weights = np.array([1.0, 0.5, 1.0, 0.0])
        for item in self.items:
            for context in CONTEXTS[:-1]:
                for k in [1, 3, FORK]:
                    index = None if context == "no_rag" else item["pr_global"]
                    self.assert_walk(item["maze"], run_episode(item["maze"], weights, context,
                                                               k, index, self.rng))
            self.assert_walk(item["maze"], run_episode(item["maze"], None, rng=self.rng))
            for use_pr, estimate in [(False, "pagerank"), (True, "pagerank"), (True, "distance")]:
                self.assert_walk(item["maze"], run_map_episode(
                    item["maze"], np.array([3.0, 1.0, 5.0, 0.0]), use_pr, FORK, self.rng,
                    estimate=estimate))

    def test_unseen_passages_do_not_change_behavior(self):
        """No leak: opening a wall the agent never saw changes nothing."""
        maze = self.items[0]["maze"]
        runs = [lambda m: run_map_episode(m, np.array([3.0, 1.0, 5.0, 0.0]), True, 1,
                                          np.random.default_rng(0)),
                lambda m: run_episode(m, np.array([1.0, 0.5, 0.0, 0.0]), "no_rag", 1, None,
                                      np.random.default_rng(0))]
        for run in runs:
            before = run(maze)
            seen = set(before.trail)
            walls = [(a, (a[0] + dr, a[1] + dc)) for a in maze.cells()
                     for dr, dc in [(0, 1), (1, 0)]
                     if (a[0] + dr, a[1] + dc) in maze.cells()
                     and (a[0] + dr, a[1] + dc) not in maze.neighbors(a)
                     and a not in seen and (a[0] + dr, a[1] + dc) not in seen]
            self.assertTrue(walls)
            self.assertEqual(run(open_wall(maze, *walls[0])).trail, before.trail)

    def test_distance_estimate_on_own_map(self):
        """Before anything is seen beyond the start, the optimistic map is an
        open grid with floor costs: the estimate is minus the grid distance."""
        from helpers.mapping import MapDistance
        maze = self.items[0]["maze"]
        estimate = MapDistance(maze.size, maze.goal)
        values = estimate.compute()
        for cell in maze.cells():
            self.assertEqual(-values[cell[0] * maze.size + cell[1]],
                             abs(cell[0] - maze.goal[0]) + abs(cell[1] - maze.goal[1]))
        # Seeing every cell makes the estimate exact: the reference cost to the goal.
        for cell in maze.cells():
            estimate.see(cell, dict(maze.neighbors(cell)))
        values = estimate.compute()
        exact = cost_to_goal(maze)
        for cell in maze.cells():
            self.assertAlmostEqual(-values[cell[0] * maze.size + cell[1]], exact[cell])
        with self.assertRaises(ValueError):
            run_map_episode(maze, None, True, 1, self.rng, estimate="bfs")

    def test_agent_only_uses_environment_observations(self):
        maze = example_maze(weighted=True)
        result = run_map_episode(maze, np.array([3.0, 1.0, 0.0, 0.0]), rng=self.rng)
        self.assert_walk(maze, result)
        self.assertEqual(result.lookups, 0)

    def test_scorer_learns_informative_feature(self):
        rng = np.random.default_rng(0)
        decisions = []
        for _ in range(200):
            F = rng.normal(size=(3, 4))
            decisions.append((F, int(np.argmax(F[:, 0]))))
        w = train_scorer(decisions)
        self.assertGreater(w[0], 2 * np.abs(w[1:]).max())

    def test_training_maze_lookup(self):
        items = make_set(6, 6, 0.1, False, np.random.default_rng(4))
        index, w = build_knn(items, np.random.default_rng(5), learned=True)
        self.assertEqual(index.E.shape[1], 32)
        self.assertEqual(len(w), 4)
        result = run_episode(items[0]["maze"], w, KNN, 1, index, np.random.default_rng(6))
        self.assert_walk(items[0]["maze"], result)
        raw, _ = build_knn(items, np.random.default_rng(5), learned=False)
        self.assertEqual(raw.E.shape[1], KEY_DIM)


class ScheduleAndPageRankTests(unittest.TestCase):
    def test_fork_schedule(self):
        center = (1, 1)
        edges = [e for v in [(0, 1), (1, 0), (1, 2), (2, 1)]
                 for e in [(center, v, 1), (v, center, 1)]]
        maze = Maze(3, edges, (0, 1), (2, 1))
        session = RetrievalSession(compute_pagerank(maze), "rag_visited_nodes", FORK)
        env = Environment(maze)
        self.assertTrue(session.retrieve(env.reset()))                 # move 0
        self.assertTrue(session.retrieve(env.step("down").observation))  # 3 unvisited exits
        self.assertEqual(session.retrieve(env.step("left").observation), ())  # dead end
        self.assertTrue(session.retrieve(env.step("right").observation))  # back: 2 unvisited
        self.assertEqual(session.retrieve(env.step("right").observation), ())  # dead end
        for k in ["forks", 0]:
            with self.assertRaises(ValueError):
                RetrievalSession(compute_pagerank(maze), "no_rag", k)

    def test_goal_pagerank_falls_with_distance_from_goal(self):
        corridor = [((0, c), (0, c + 1), 1) for c in range(4)]
        edges = [e for u, v, cost in corridor for e in [(u, v, cost), (v, u, cost)]]
        maze = Maze(5, edges, (0, 0), (0, 4))
        index = compute_pagerank(maze, personalization="goal")
        row = [index.scores[(0, c)] for c in range(5)]
        self.assertEqual(row[:4], sorted(row[:4]))  # the dead-end goal feeds its neighbor
        self.assertAlmostEqual(sum(index.scores.values()), 1, places=10)
        self.assertEqual(index.metadata.personalization, "goal_teleport_oracle")
        self.assertEqual(index.scores[(4, 4)], 0)
        with self.assertRaises(ValueError):
            compute_pagerank(maze, personalization="start")

    def test_goal_pagerank_far_cells_are_precise(self):
        """Exact linear solve on a long weighted maze: every reachable score,
        however small, matches to a relative 1e-9 (not just the total)."""
        maze = generate_maze(12, np.random.default_rng(2), weighted=True)
        index = compute_pagerank(maze, personalization="goal")
        cells = maze.cells()
        at = {cell: i for i, cell in enumerate(cells)}
        P = np.zeros((len(cells), len(cells)))
        for u in cells:
            weights = {v: 1 / cost for v, cost in maze.neighbors(u).items()}
            for v, w in weights.items():
                P[at[v], at[u]] = w / sum(weights.values())
        teleport = np.array([float(cell == maze.goal) for cell in cells])
        exact = np.linalg.solve(np.eye(len(cells)) - 0.85 * P, 0.15 * teleport)
        for cell in cells:
            self.assertLess(abs(index.scores[cell] - exact[at[cell]]) / exact[at[cell]], 1e-9)
        self.assertLess(min(exact), 1e-9)  # far cells really are tiny


class ExperimentTests(unittest.TestCase):
    def test_small_run_writes_every_condition(self):
        with TemporaryDirectory() as out:
            summary = run_experiment(size=5, train=4, test=3, seed=1, out=out, verbose=False)
            self.assertTrue(os.path.exists(os.path.join(out, "results.csv")))
            for _, label, _, _ in conditions():
                self.assertIn(label, summary)
            with open(os.path.join(out, "results.csv")) as f:
                self.assertEqual(sum(1 for _ in f), 1 + 2 * 3 * len(conditions()))


if __name__ == "__main__":
    unittest.main()
