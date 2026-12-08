"""Run with python -m unittest -v. Core tests need only the standard library."""

from dataclasses import asdict
from math import inf
from random import Random
import unittest

from helpers.examples import example_maze
from helpers.maze import Environment, Maze
from helpers.solvers import bfs, dijkstra


class StageOneTests(unittest.TestCase):
    def assert_route(self, maze, result):
        self.assertEqual(result.path[0], maze.start)
        self.assertEqual(result.path[-1], maze.goal)
        actual_cost = sum(maze.neighbors(u)[v]
                          for u, v in zip(result.path, result.path[1:]))
        self.assertEqual(result.cost, actual_cost)
        self.assertGreaterEqual(result.runtime_seconds, 0)

    def test_bfs_shortest_known_route(self):
        maze = example_maze()
        result = bfs(maze)
        self.assertEqual(result.path, ((0, 0), (0, 1), (0, 2)))
        self.assertEqual(result.cost, 2)
        self.assert_route(maze, result)

    def test_weighted_longer_route_is_cheaper(self):
        maze = example_maze(weighted=True)
        result = dijkstra(maze)
        self.assertEqual((result.moves, result.cost), (6, 6))
        self.assertLess(result.cost, 10)  # short top route costs 5 + 5
        self.assert_route(maze, result)
        fewest = bfs(maze)  # fewest moves, but the expensive top route
        self.assertEqual((fewest.moves, fewest.cost), (2, 10))
        self.assert_route(maze, fewest)

    def test_unit_cost_agreement_on_varied_graphs(self):
        for seed in range(30):
            rng = Random(seed)
            edges = []
            for r in range(4):
                for c in range(4):
                    for dr, dc in [(1, 0), (0, 1)]:
                        v = (r + dr, c + dc)
                        if 0 <= v[0] < 4 and 0 <= v[1] < 4 and rng.random() < .55:
                            edges += [((r, c), v, 1), (v, (r, c), 1)]
            maze = Maze(4, edges, (0, 0), (3, 3))
            a, b = bfs(maze), dijkstra(maze)
            self.assertEqual((a.found, a.cost), (b.found, b.cost))
            if a.found:
                self.assert_route(maze, a)
                self.assert_route(maze, b)

    def test_walls_invalid_moves_and_budget(self):
        maze = Maze(2, [((0, 0), (0, 1), 2), ((0, 1), (0, 0), 2)], (0, 0), (1, 1))
        env = Environment(maze, max_steps=4)
        self.assertEqual(env.legal_actions(), ("right",))
        for action in ["down", "diagonal"]:
            result = env.step(action)
            self.assertFalse(result.valid)
            self.assertEqual(result.observation.position, (0, 0))
            self.assertEqual(result.cost, 0)
        result = env.step("right")
        self.assertTrue(result.valid)
        self.assertEqual(result.observation.total_cost, 2)
        result = env.step("down")  # wall
        self.assertFalse(result.valid)
        self.assertEqual(result.observation.position, (0, 1))
        self.assertTrue(result.observation.truncated)
        self.assertFalse(result.observation.terminated)
        self.assertEqual((result.observation.attempts, result.observation.moves), (4, 1))
        with self.assertRaises(RuntimeError):
            env.step("right")
        reset = env.reset()
        self.assertEqual((reset.position, reset.attempts, reset.total_cost), ((0, 0), 0, 0))

    def test_goal_on_last_attempt_and_two_way_movement(self):
        env = Environment(example_maze(), max_steps=4)
        for action in ["right", "left", "right", "right"]:
            result = env.step(action)
            self.assertTrue(result.valid)
        self.assertTrue(result.observation.terminated)
        self.assertFalse(result.observation.truncated)
        self.assertEqual(result.reason, "goal")
        self.assertEqual(env.legal_actions(), ())
        with self.assertRaises(RuntimeError):
            env.step("left")

    def test_unreachable(self):
        maze = Maze(2, [], (0, 0), (1, 1))
        for solver in [bfs, dijkstra]:
            result = solver(maze)
            self.assertFalse(result.found)
            self.assertEqual((result.path, result.cost, result.moves), ((), inf, None))
        env = Environment(maze, max_steps=1)
        self.assertFalse(env.observe().terminated)
        self.assertTrue(env.step("right").observation.truncated)

    def test_start_is_goal(self):
        maze = Maze(1, [], (0, 0), (0, 0))
        for solver in [bfs, dijkstra]:
            result = solver(maze)
            self.assertEqual((result.path, result.cost, result.moves), (((0, 0),), 0, 0))
        env = Environment(maze)
        self.assertTrue(env.reset().terminated)
        with self.assertRaises(RuntimeError):
            env.step("up")

    def test_nonnegative_costs_and_zero_cost_cycle(self):
        passages = [((0, 0), (0, 1), 0), ((0, 1), (1, 1), 1),
                    ((0, 0), (1, 0), 5), ((1, 0), (1, 1), 1)]
        edges = [e for u, v, cost in passages for e in [(u, v, cost), (v, u, cost)]]
        maze = Maze(2, edges, (0, 0), (1, 1))
        result = dijkstra(maze)
        self.assertEqual(result.cost, 1)
        self.assert_route(maze, result)
        for cost in [-1, inf, float("nan")]:
            with self.assertRaises(ValueError):
                Maze(2, [((0, 0), (0, 1), cost), ((0, 1), (0, 0), cost)], (0, 0), (1, 1))

    def test_one_way_and_unequal_reverse_costs_rejected(self):
        for edges in [[((0, 0), (0, 1), 1)],
                      [((0, 0), (0, 1), 1), ((0, 1), (0, 0), 2)]]:
            with self.assertRaises(ValueError):
                Maze(2, edges, (0, 0), (1, 1))

    def test_bad_geometry_and_duplicates(self):
        for target in [(1, 1), (0, 2), (-1, 0), (0, 0)]:
            with self.assertRaises(ValueError):
                Maze(2, [((0, 0), target, 1)], (0, 0), (1, 1))
        with self.assertRaises(ValueError):
            Maze(2, [((0, 0), (0, 1), 1)] * 2, (0, 0), (1, 1))
        for size in [0, -1, True, 2.5]:
            with self.assertRaises(ValueError):
                Maze(size, [], (0, 0), (0, 0))

    def test_observations_are_local_snapshots(self):
        maze = example_maze()
        env = Environment(maze)
        observation = env.observe()
        self.assertEqual(set(asdict(observation)), {
            "position", "goal", "size", "legal_actions", "action_costs",
            "attempts", "moves", "total_cost", "terminated", "truncated",
        })
        optimum = bfs(maze)
        self.assertEqual(env.observe(), observation)
        env.step("right")
        self.assertEqual(observation.position, (0, 0))
        self.assertEqual(optimum.cost, 2)
        with self.assertRaises(TypeError):
            maze.neighbors((0, 0))[(0, 1)] = 99


if __name__ == "__main__":
    unittest.main()
