"""Graph acceleration must preserve the original public safety predicate."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

import bafm.belief as belief
from classes.utils import MapInfo


def legacy_mask(coords, rows, cols, info, radius, clearance):
    return np.array([belief.segment_safe(coords[i], coords[j], info, radius, clearance)
                     for i, j in zip(rows, cols)], dtype=bool)


class GraphSafetyParityTests(unittest.TestCase):
    def assert_mask_equal(self, coords, rows, cols, info, radius, clearance=None):
        actual = belief._graph_segment_mask(coords, rows, cols, info, radius, clearance)
        expected = legacy_mask(coords, rows, cols, info, radius, clearance)
        np.testing.assert_array_equal(actual, expected)

    def test_randomized_geometry_frames_and_clearance(self):
        rng = np.random.default_rng(20261215)
        for cell_size in (.1, .4, 1.):
            grid = rng.choice([255, 127, 1], size=(23, 31), p=[.9, .05, .05])
            info = MapInfo(grid, -3.2, 1.7, cell_size)
            # Includes zero-length edges, both directions, rounded endpoints,
            # negative indices and the far boundary.
            coords = rng.uniform([-2, -2], [33, 25], size=(120, 2)) * cell_size + [-3.2, 1.7]
            rows = rng.integers(0, len(coords), 300).tolist()
            cols = rng.integers(0, len(coords), 300).tolist()
            clearance = distance_transform_edt(np.pad(grid == 255, 1))[1:-1, 1:-1] * cell_size
            for radius in (0., .2, .7):
                self.assert_mask_equal(coords, rows, cols, info, radius, clearance)
            self.assert_mask_equal(coords, rows[:20], cols[:20], info, .2)

    def test_diagonal_side_cells_boundaries_and_fresh_map(self):
        grid = np.full((8, 9), 255)
        info = MapInfo(grid, 0., 0., 1.)
        coords = np.array([[1., 1.], [2., 2.], [-1., 1.], [9., 7.], [0., 0.]])
        rows, cols = [0, 1, 0, 0, 4], [1, 0, 2, 3, 4]
        self.assert_mask_equal(coords, rows, cols, info, 0.)
        self.assertTrue(belief._graph_segment_mask(coords, [0], [1], info, 0., None)[0])
        grid[1, 2] = 127  # A diagonal side cell, not either endpoint.
        self.assert_mask_equal(coords, rows, cols, info, 0.)
        self.assertFalse(belief._graph_segment_mask(coords, [0], [1], info, 0., None)[0])
        grid[1, 2] = 255
        self.assertTrue(belief._graph_segment_mask(coords, [0], [1], info, 0., None)[0])
        clearance = np.full(grid.shape, 2.)
        clearance[1, 1] = .7
        self.assert_mask_equal(coords, rows, cols, info, .2, clearance)
        clearance[1, 1] = np.nextafter(.7, 0.)
        self.assert_mask_equal(coords, rows, cols, info, .2, clearance)
        self.assertFalse(belief._graph_segment_mask(coords, [0], [1], info, .2, clearance)[0])
        self.assertEqual(belief._graph_segment_mask(coords, [], [], info, .2, clearance).shape, (0,))

    def test_cache_is_bounded_immutable_geometry_only(self):
        cells = belief._segment_cells(0, 0, 4, 4)
        self.assertFalse(cells.flags.writeable)
        self.assertEqual(belief._segment_cells.cache_info().maxsize, 32768)
        with self.assertRaises(ValueError):
            cells[0, 0] = 99

    def test_real_map_belief_and_receding_horizon_parity(self):
        from classes.env.env import Env
        from classes.agent.agent import Agent
        from classes.agent.node_manager import NodeManager

        env = Env(0, test=True)
        manager = NodeManager()
        robot = Agent(0, manager, 'cpu')
        for _ in range(3):
            location = env.robot_locations[0].copy()
            robot.update_graph(env.belief_info, location)
            fast = belief.build_belief(manager, location, env.belief_info, {}, radius=.2)
            with patch.object(belief, '_graph_segment_mask', legacy_mask):
                old = belief.build_belief(manager, location, env.belief_info, {}, radius=.2)
            for name in ('features', 'coords', 'distances', 'segment_components'):
                np.testing.assert_array_equal(getattr(fast, name), getattr(old, name))
            self.assertEqual(fast.frontiers, old.frontiers)
            self.assertEqual(len(fast.paths), len(old.paths))
            for a, b in zip(fast.paths, old.paths):
                np.testing.assert_array_equal(a, b)
            target, _, _ = belief.safe_target(fast, 0, location, env.belief_info, .2)
            self.assertIsNotNone(target)
            env.step(target, 0)


if __name__ == '__main__':
    unittest.main()
