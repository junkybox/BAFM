import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from bafm.config import load
from bafm.flow import PrefixFlow
from bafm.selective import SelectivePlanner, open_tour, tour_costs


class SelectiveTests(unittest.TestCase):
    def test_open_path_against_enumeration(self):
        points = np.random.default_rng(7).normal(size=(6, 2))
        d = np.linalg.norm(points[:, None] - points, axis=-1)
        expected = []
        for i in range(len(points)):
            suffixes = itertools.permutations(j for j in range(len(points)) if j != i)
            expected.append(min(sum(d[u, v] for u, v in zip((i,)+seq, seq)) for seq in suffixes))
        np.testing.assert_allclose(open_tour(d), expected)
        np.testing.assert_equal(open_tour(np.zeros((1, 1))), [0.])

    def check_stream(self, device):
        torch.manual_seed(41)
        flow = PrefixFlow(hidden=16).to(device)
        x = torch.randn(17, 8, device=device)
        a, b = [torch.Generator(device=device).manual_seed(11) for _ in range(2)]
        for n in (2, 12, 4, 17):
            reference = flow.sample(x[:n], 16, 4, generator=a)
            probes = torch.arange(min(n, 15), device=device)
            bank = flow.sample(x[:n], 16, 4, generator=b, probes=probes)
            torch.testing.assert_close(reference[0], bank[0])
            torch.testing.assert_close(bank[1:1+len(probes), 0], probes)
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
            self.assertTrue(all(len(set(row)) == len(row) for row in bank.tolist()))
            support = torch.zeros(2, n, dtype=torch.bool, device=device)
            support[0, -1] = True
            support[1, 0] = True
            ref = flow.sample(x[:n], 16, 4, generator=a)
            conditional = flow.sample(x[:n], 16, 4, generator=b, root_support=support)
            torch.testing.assert_close(ref[0], conditional[0])
            self.assertEqual(conditional[1:3, 0].tolist(), [n-1, 0])
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
            self.assertTrue(all(len(set(row)) == len(row) for row in conditional.tolist()))
        with self.assertRaises(ValueError):
            flow.sample(x, 16, 4, root_support=torch.zeros_like(support))
        for probes in (torch.tensor([-1]), torch.tensor([17]), torch.arange(16)):
            with self.assertRaises(ValueError):
                flow.sample(x, 16, 4, probes=probes.to(device))

    def test_static_reference_cpu(self):
        self.check_stream('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_static_reference_cuda(self):
        self.check_stream('cuda:0')

    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = load('bafm/configs/transit.json')
        self.belief = SimpleNamespace(
            paths=[[np.array([-4., 0.])], [np.array([4., 0.])]],
            frontiers=[{(1, 0), (2, 0)}, {(2, 0)}],
            distances=np.array([[0., 4., 4.], [4., 0., 8.], [4., 8., 0.]]),
            segment_components=np.array([[0., 4., 4., .1, 0.], [0., 4., 4., .1, 0.]]),
            edge_distances=np.array([[0., 8.], [8., 0.]]))
        self.policy = Mock()
        self.policy.sample.return_value = torch.tensor([[1, 0], [0, 1], [1, 0]])

    def plan(self, planner):
        return planner.choose(self.policy, torch.zeros(2, 8), self.belief, None, None, None)

    def test_feedback_switch_and_revisit(self):
        costs, anchors = tour_costs(self.belief, np.array([1, 0, 1]))
        self.assertEqual(anchors, [0])
        np.testing.assert_allclose(costs, [12., 4., 12.])
        controller = SelectivePlanner(self.cfg, None, 20)
        self.assertEqual(int(self.plan(controller)[0][0]), 1)
        controller.observe(40., 4.)
        controller.observe(0., 4.)
        seq, _, log = self.plan(controller)
        self.assertEqual(int(seq[0]), 0)
        self.assertEqual(log['selective_travel_saving_m'], 8.)
        self.belief.segment_components[0, 4] = 4.
        self.assertEqual(int(self.plan(controller)[0][0]), 1)
        controller.observe(100., 4.)
        self.assertFalse(self.plan(controller)[2]['selective_active'])
        for feedback in [(0., 0.), (-1., 1.), (float('nan'), 2.)]:
            with self.assertRaises(ValueError):
                controller.observe(*feedback)

    def test_immediate_gain_cannot_overrule_long_detour(self):
        with patch('bafm.selective.FrozenGain') as predictor:
            planner = SelectivePlanner(load('bafm/configs/selective.json'), None, 20)
        predictor.return_value.score.return_value = (torch.zeros(3), torch.tensor([0., 100., 0.]),
                                                    torch.full((3,), 100.), 2)
        self.belief.frontiers.reverse()
        self.plan(planner)
        predictor.return_value.score.assert_not_called()
        planner.observe(0., 4.)
        self.assertEqual(int(self.plan(planner)[0][0]), 1)
        predictor.return_value.score.assert_called_once()

    def test_deferred_locations_restore_and_follow_new_indices(self):
        with patch('bafm.selective.FrozenGain') as predictor:
            planner = SelectivePlanner(load('bafm/configs/defer.json'), None, 20)
        predictor.return_value.score.return_value = (None, torch.tensor([1.]), torch.tensor([10.]), 1)
        self.belief.frontiers = [{(-40, 0)}, {(8, 0)}]
        self.belief.distances = np.array([[0., 28., 4.], [28., 0., 32.], [4., 32., 0.]])
        planner.observe(40., 4.)
        seq, estimate, diagnostic = self.plan(planner)
        self.assertEqual(int(seq[0]), 0)
        self.assertTrue(diagnostic['selective_new_deferral'])
        self.assertEqual(planner.deferred, {(8, 0)})
        self.assertIsNone(estimate)  # reference prediction must not label alternative
        self.belief.frontiers.reverse()
        self.belief.distances = np.array([[0., 4., 28.], [4., 0., 32.], [28., 32., 0.]])
        self.policy.sample.return_value = torch.tensor([[0, 1], [1, 0], [0, 1]])
        self.assertEqual(int(self.plan(planner)[0][0]), 1)
        self.assertEqual(self.policy.sample.call_args.kwargs['root_support'].tolist(), [[False, True]])
        self.belief.frontiers = [{(8, 0)}, {(8, 0)}]
        restored, _, log = self.plan(planner)
        self.assertTrue(log['selective_restored'])
        self.assertFalse(planner.deferred)
        self.assertEqual(int(restored[0]), 0)
        predictor.return_value.score.assert_called_once()

    def test_bounded_scan_cap_and_recovery_after_exhaustion(self):
        with patch('bafm.selective.FrozenGain') as predictor:
            ctrl = SelectivePlanner(load('bafm/configs/defer_bounded.json'), None, 20)
        original = [{(-40, 0)}, {(8, 0)}]
        self.belief.frontiers = original
        self.belief.distances = np.array([[0., 28., 4.], [28., 0., 32.], [4., 32., 0.]])
        ctrl.observe(40., 4.)
        def result(gain, upper):
            predictor.return_value.score.return_value = (None, torch.tensor([gain]), torch.tensor([upper]), 1)
            return self.plan(ctrl)[2]
        self.assertFalse(result(1., 16.01)['selective_new_deferral'])
        self.assertTrue(result(1., 16.)['selective_new_deferral'])
        self.belief.frontiers = [{(8, 0)}, {(8, 0)}]
        self.assertTrue(self.plan(ctrl)[2]['selective_restored'])
        self.belief.frontiers = original
        ctrl.observe(0., 4.)
        self.assertFalse(result(0., 1.)['selective_new_deferral'])
        ctrl.observe(1., 4.)
        self.assertTrue(result(0., 1.)['selective_new_deferral'])

    def test_no_skip_for_remote_first_frontier_or_zero_detour(self):
        with patch('bafm.selective.FrozenGain') as predictor:
            ctrl = SelectivePlanner(load('bafm/configs/defer_geo.json'), None, 20)
        self.assertEqual(predictor.call_args.args[0]['mode'], 'cf_upper')
        ctrl.observe(40., 4.)
        self.belief.frontiers = [{(-40, 0)}, {(8, 0)}]
        self.belief.distances = np.array([[0., 28., 4.], [28., 0., 24.], [4., 24., 0.]])
        self.assertFalse(self.plan(ctrl)[2]['selective_new_deferral'])
        self.belief.paths[1].append(np.array([8., 0.]))
        self.belief.distances[1, 2] = self.belief.distances[2, 1] = 32.
        self.assertFalse(self.plan(ctrl)[2]['selective_new_deferral'])
        predictor.return_value.score.assert_not_called()
