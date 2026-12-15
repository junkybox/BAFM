import unittest

import numpy as np
import torch

from bafm.belief import Belief
from bafm.config import load
from bafm.reward import RewardModel, score_sequences


def fixture():
    # The farther viewpoint at x=12 starts by executing the x=4 edge.
    return Belief(np.zeros((3, 8), dtype=np.float32), np.array([[4., 0.], [12., 0.], [20., 0.]]),
                  np.array([[0., 4., 12., 20.], [4., 0., 8., 16.],
                            [12., 8., 0., 8.], [20., 16., 8., 0.]]),
                  [[np.array([4., 0.])], [np.array([4., 0.]), np.array([12., 0.])],
                   [np.array([4., 0.]), np.array([12., 0.]), np.array([20., 0.])]],
                  [{'a', 'b'}, {'b', 'c', 'd'}, {'c', 'd', 'e'}],
                  np.array([[10., 4., 4., 0., 0.]]*3, dtype=np.float32))


class FrontierCompletionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load()
        self.cfg.update(route_cost=1., frontier_completion=True,
                        frontier_area=2., weights=[1., 1., 0., 0., 0.], discount=.5)
        self.reward = RewardModel()

    def test_immediate_viewpoint_has_no_extra_gain(self):
        b = fixture()
        mean, _ = score_sequences(b, torch.tensor([[0]]), self.reward, self.cfg)
        self.assertEqual(float(mean[0]), 10.-4.)

    def test_remote_viewpoint_credits_only_additional_frontiers(self):
        b = fixture()
        mean, _ = score_sequences(b, torch.tensor([[1]]), self.reward, self.cfg)
        # Segment gain 10, complete travel 12, only c,d beyond edge visibility.
        self.assertEqual(float(mean[0]), 10.-12.+2*2.)

    def test_overlapping_edge_visibility_is_subtracted(self):
        b = fixture(); b.frontiers[0] = {'b', 'c', 'd'}
        mean, _ = score_sequences(b, torch.tensor([[1]]), self.reward, self.cfg)
        self.assertEqual(float(mean[0]), 10.-12.)

    def test_route_cost_is_charged_once_and_tail_novelty_excludes_edge(self):
        b = fixture()
        b.frontiers = [{'a'}, {'b'}, {'a', 'b', 'c'}]
        mean, _ = score_sequences(b, torch.tensor([[1, 2]]), self.reward, self.cfg)
        # 10 immediate gain + b(2) - total first travel(12), then only c(2)
        # adds novel visibility after both the first edge and first target.
        self.assertEqual(float(mean[0]), 10.+2.-12.+.5*(2.-8.))

    def test_legacy_disabled_does_not_credit_remote_target(self):
        self.cfg['frontier_completion'] = False
        mean, _ = score_sequences(fixture(), torch.tensor([[1]]), self.reward, self.cfg)
        self.assertEqual(float(mean[0]), 10.-12.)

    def test_requires_complete_travel_cost(self):
        self.cfg['route_cost'] = 0.
        with self.assertRaises(ValueError):
            score_sequences(fixture(), torch.tensor([[1]]), self.reward, self.cfg)

    def test_missing_edge_viewpoint_is_explicitly_optimistic(self):
        b = fixture(); b.paths[1][0] = np.array([2., 0.])
        mean, _ = score_sequences(b, torch.tensor([[1]]), self.reward, self.cfg)
        self.assertEqual(float(mean[0]), 10.-12.+3*2.)


if __name__ == '__main__': unittest.main()
