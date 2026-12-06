"""Focused Stage 2 checks; no third-party packages required."""

from dataclasses import asdict
import unittest

from helpers.examples import example_maze, retrieval_maze
from helpers.maze import Environment, Maze
from helpers.retrieval import MODES, PageRankConfig, RetrievalSession, compute_pagerank
from helpers.solvers import bfs, dijkstra


def coordinates(records):
    return tuple(record.cell for record in records)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.maze = retrieval_maze()
        self.index = compute_pagerank(self.maze)

    def test_exact_selector_membership_and_deduplication(self):
        current = (1, 1)
        visited = [(0, 0), (1, 0), (1, 0)]  # current added even if caller omitted it
        expected = {
            'no_rag': (),
            'rag_outgoing_neighbors': ((1, 0), (1, 2)),
            'rag_visited_nodes': ((0, 0), (1, 0), (1, 1)),
            'rag_geometric_neighbors': ((0, 1), (1, 0), (1, 2), (2, 1)),
        }
        for mode in MODES:
            records = self.index.retrieve(mode, current, visited)
            self.assertEqual(coordinates(records), expected[mode])
            for record in records:
                self.assertEqual(set(asdict(record)), {'cell', 'score'})
                self.assertEqual(record.score, self.index.scores[record.cell])

    def test_geometric_boundary(self):
        self.assertEqual(coordinates(self.index.retrieve('rag_geometric_neighbors', (0, 0))),
                         ((0, 1), (1, 0)))

    def test_pagerank_known_directed_solution_with_dangling_nodes(self):
        maze = Maze(2, [((0, 0), (0, 1), 100)], (0, 0), (1, 1))
        index = compute_pagerank(maze)
        # Uniform dangling redistribution: b = (1 + alpha)*a, 3a+b=1.
        for cell, score in index.scores.items():
            expected = 1.85 / 4.85 if cell == (0, 1) else 1 / 4.85
            self.assertAlmostEqual(score, expected, places=11)
        self.assertAlmostEqual(sum(index.scores.values()), 1, places=12)
        self.assertTrue(all(score > 0 for score in index.scores.values()))

    def test_isolated_cells_and_singleton(self):
        for size in [1, 3]:
            index = compute_pagerank(Maze(size, [], (0, 0), (0, 0)))
            self.assertEqual(len(index.scores), size * size)
            for score in index.scores.values():
                self.assertAlmostEqual(score, 1 / (size * size))

    def test_stable_order_independent_of_edge_and_visit_order(self):
        reverse = Maze(3, reversed(self.maze.edges()), self.maze.start, self.maze.goal)
        other = compute_pagerank(reverse)
        self.assertEqual(dict(other.scores), dict(self.index.scores))
        visited = [(1, 1), (0, 0), (1, 0), (0, 0)]
        a = self.index.retrieve('rag_visited_nodes', (1, 1), visited)
        b = other.retrieve('rag_visited_nodes', (1, 1), reversed(visited))
        self.assertEqual(a, b)
        self.assertEqual(coordinates(a), tuple(sorted(set(visited))))

    def test_costs_ignored_without_changing_navigation_or_references(self):
        unit, weighted = example_maze(), example_maze(weighted=True)
        before = weighted.edges()
        baseline = dijkstra(weighted)
        scores = compute_pagerank(weighted).scores
        self.assertEqual(dict(scores), dict(compute_pagerank(unit).scores))
        # Include zero-cost edges: they still carry equal transition strength.
        changed = Maze(3, [(u, v, i % 3 * 20) for i, (u, v, _) in enumerate(before)],
                       weighted.start, weighted.goal)
        self.assertEqual(dict(scores), dict(compute_pagerank(changed).scores))
        self.assertEqual(weighted.edges(), before)
        self.assertEqual((dijkstra(weighted).path, dijkstra(weighted).cost),
                         (baseline.path, baseline.cost))
        self.assertEqual((bfs(unit).cost, baseline.cost), (2, 6))
        env = Environment(weighted)
        self.assertEqual(env.step('right').cost, 5)

    def test_goal_independence_and_preparation_metadata(self):
        maze = Maze(3, self.maze.edges(), (2, 0), (0, 2))
        self.assertEqual(dict(compute_pagerank(maze).scores), dict(self.index.scores))
        metadata = self.index.metadata
        self.assertEqual(metadata.graph_scope, 'full_directed_maze')
        self.assertEqual(metadata.node_count, 9)
        self.assertEqual(metadata.edge_count, 7)
        self.assertEqual(metadata.config, PageRankConfig())
        self.assertIn('ignore_movement_costs', metadata.transition_weights)
        self.assertEqual(metadata.personalization, 'uniform_non_personalized')
        self.assertEqual(metadata.dangling_distribution, 'uniform_all_cells')
        self.assertGreater(metadata.iterations, 0)
        self.assertLessEqual(metadata.residual_l1, metadata.config.tolerance)
        self.assertGreaterEqual(metadata.preparation_seconds, 0)
        with self.assertRaises(TypeError):
            self.index.scores[(0, 0)] = 1

    def test_schedule_initial_every_k_moves_invalids_and_no_repeated_records(self):
        env = Environment(self.maze)
        session = RetrievalSession(self.index, 'rag_visited_nodes', k=2)
        self.assertEqual(coordinates(session.retrieve(env.reset())), ((0, 0),))
        self.assertEqual(session.retrieve(env.observe()), ())  # event not replayed
        self.assertEqual(session.retrieve(env.step('down').observation), ())  # move 1
        self.assertEqual(session.retrieve(env.step('left').observation), ())  # invalid
        records = session.retrieve(env.step('right').observation)  # move 2
        self.assertEqual(coordinates(records), ((0, 0), (1, 0), (1, 1)))
        self.assertEqual(session.retrieve(env.step('down').observation), ())  # wall
        self.assertEqual(session.retrieve(env.step('left').observation), ())  # move 3
        self.assertEqual(session.retrieve(env.step('right').observation), records)  # 4
        session.reset()
        self.assertEqual(coordinates(session.retrieve(env.reset())), ((0, 0),))

    def test_default_schedule_and_no_rag(self):
        env = Environment(self.maze)
        session = RetrievalSession(self.index, 'rag_visited_nodes')
        no_rag = RetrievalSession(self.index, 'no_rag')
        for observation in [env.reset(), env.step('down').observation,
                            env.step('right').observation]:
            self.assertTrue(session.retrieve(observation))
            self.assertEqual(no_rag.retrieve(observation), ())

    def test_retrieval_does_not_change_state_or_legal_actions(self):
        env = Environment(self.maze)
        env.step('down')
        env.step('right')
        observation, edges = env.observe(), self.maze.edges()
        for mode in MODES:
            self.index.retrieve(mode, observation.position, [(0, 0), (1, 0)])
            self.assertEqual(env.observe(), observation)
            self.assertEqual(env.legal_actions(), ('left', 'right'))
            self.assertEqual(self.maze.edges(), edges)
        self.assertIn((2, 1), coordinates(self.index.retrieve(
            'rag_geometric_neighbors', observation.position)))
        for action in ['up', 'down']:  # incoming-only edge, then solid wall
            result = env.step(action)
            self.assertFalse(result.valid)
            self.assertEqual(result.observation.position, (1, 1))
            self.assertEqual(result.observation.total_cost, 2)

    def test_episode_ends_and_schedule_usage_errors(self):
        env = Environment(example_maze())
        session = RetrievalSession(compute_pagerank(example_maze()), 'rag_visited_nodes')
        session.retrieve(env.reset())
        session.retrieve(env.step('right').observation)
        self.assertTrue(session.retrieve(env.step('right').observation))  # final boundary
        session.reset()
        with self.assertRaises(ValueError):
            session.retrieve(env.observe())  # must start at move 0
        env = Environment(self.maze, max_steps=1)
        session = RetrievalSession(self.index, 'rag_visited_nodes')
        session.retrieve(env.reset())
        self.assertEqual(session.retrieve(env.step('up').observation), ())  # truncated
        env = Environment(self.maze)
        session.reset()
        session.retrieve(env.reset())
        env.step('down')
        env.step('right')
        with self.assertRaises(ValueError):
            session.retrieve(env.observe())  # skipped an intermediate observation
        same = Maze(1, [], (0, 0), (0, 0))
        self.assertEqual(coordinates(RetrievalSession(compute_pagerank(same), 'rag_visited_nodes')
                                    .retrieve(Environment(same).reset())), ((0, 0),))

    def test_validation_and_nonconvergence(self):
        for kwargs in [{'damping': 1}, {'damping': -1}, {'damping': float('nan')},
                       {'tolerance': 0}, {'tolerance': float('inf')},
                       {'max_iterations': 0}, {'max_iterations': True}]:
            with self.assertRaises(ValueError):
                PageRankConfig(**kwargs)
        with self.assertRaises(RuntimeError):
            compute_pagerank(self.maze, PageRankConfig(max_iterations=1))
        for k in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                RetrievalSession(self.index, 'no_rag', k=k)
        with self.assertRaises(ValueError):
            self.index.retrieve('unknown', (0, 0))
        with self.assertRaises(ValueError):
            self.index.retrieve('rag_visited_nodes', (0, 0), [(9, 9)])


if __name__ == '__main__':
    unittest.main()
