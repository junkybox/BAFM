import unittest
from types import SimpleNamespace

import numpy as np
import torch

from bafm.belief import Belief
from bafm.decision_gate import choose_with_gate


def belief():
    features = np.array([[.08, 0., .1, .08, .2, 0., .4, .2],
                         [.12, 0., .1, .12, .2, 0., .9, .2],
                         [0., .08, .2, .08, .3, 0., .5, .2]], dtype=np.float32)
    components = np.array([[100., 4., 4., .2, 0.], [100., 4., 4., .2, 0.],
                           [200., 4., 4., .3, 0.]], dtype=np.float32)
    return Belief(features, np.array([[8., 0.], [12., 0.], [0., 8.]]), np.ones((4, 4)),
                  [[np.array([4., 0.])], [np.array([4., 0.])], [np.array([0., 4.])]],
                  [set(), set(), set()], components)


def config():
    return dict(decision_gate=True, gate_sigma=1., gate_margin=0., reward_lcb=1.,
                weights=[.01, .1, .01, .1, .1])


class Reward:
    ready = True
    def __init__(self, uncertainty=.1):
        self.uncertainty = uncertainty
    def predict(self, x, prior, cost):
        # Distinct edge [0,4] has immediate reward 2; aliases of [4,0] have 0.
        return x[:, 1]*50, torch.full_like(prior, self.uncertainty)


class DecisionGateTests(unittest.TestCase):
    def inputs(self, device='cpu'):
        return (belief(), torch.tensor([[0, 2], [1, 2], [2, 0]], device=device),
                torch.tensor([0., 1., 10.], device=device), torch.zeros(3, device=device))

    def test_warmup_retains_reference_exactly(self):
        b, seq, mean, std = self.inputs()
        index, log = choose_with_gate(b, seq, mean, std, SimpleNamespace(ready=False), config())
        self.assertEqual(index, 0)
        self.assertFalse(log['gate_ready'])
        self.assertTrue(log['gate_blocked_raw_winner'])
        self.assertEqual(log['gate_eligible_edges'], 1)
        self.assertFalse(log['gate_override'])

    def test_confident_deviation(self):
        b, seq, mean, std = self.inputs()
        index, log = choose_with_gate(b, seq, mean, std, Reward(), config())
        self.assertEqual(index, 2)
        self.assertTrue(log['gate_override'])
        self.assertGreater(log['gate_predicted_advantage_lcb'], 1.)
        self.assertEqual(log['gate_reference_edge'], [4., 0.])
        self.assertEqual(log['gate_selected_edge'], [0., 4.])

    def test_uncertainty_blocks_alternative_but_alias_is_eligible(self):
        b, seq, mean, std = self.inputs()
        index, log = choose_with_gate(b, seq, mean, std, Reward(2.), config())
        self.assertEqual(index, 1)
        self.assertFalse(log['gate_override'])
        self.assertTrue(log['gate_blocked_raw_winner'])
        self.assertEqual(log['gate_predicted_advantage'], 0.)
        self.assertEqual(log['gate_predicted_advantage_lcb'], 0.)
        self.assertEqual(log['gate_rejected_candidate_count'], 1)

    def test_margin_is_strict(self):
        b, seq, mean, std = self.inputs()
        cfg = config(); cfg.update(gate_sigma=0., gate_margin=2.)
        index, _ = choose_with_gate(b, seq, mean, std, Reward(0.), cfg)
        self.assertEqual(index, 1)

    def test_disabled_gate_preserves_reranking(self):
        b, seq, mean, std = self.inputs()
        cfg = config(); cfg['decision_gate'] = False
        index, log = choose_with_gate(b, seq, mean, std, SimpleNamespace(ready=False), cfg)
        self.assertEqual(index, 2)
        self.assertFalse(log['gate_enabled'])

    def test_nonzero_reference_index_and_candidate_order(self):
        b, seq, mean, std = self.inputs()
        perm = torch.tensor([2, 0, 1])
        index, log = choose_with_gate(b, seq[perm], mean[perm], std[perm], Reward(), config(), reference_index=1)
        self.assertEqual(index, 0)
        self.assertEqual(log['gate_reference_edge'], [4., 0.])

    def test_invalid_prediction_rejected(self):
        b, seq, mean, std = self.inputs()
        mean[2] = float('nan')
        with self.assertRaises(ValueError):
            choose_with_gate(b, seq, mean, std, Reward(), config())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_matches_cpu(self):
        cpu_index, cpu_log = choose_with_gate(*self.inputs(), Reward(), config())
        cuda_index, cuda_log = choose_with_gate(*self.inputs('cuda:0'), Reward(), config())
        self.assertEqual(cpu_index, cuda_index)
        for key in ('gate_eligible_edges', 'gate_rejected_candidate_count', 'gate_override',
                    'gate_reference_edge', 'gate_selected_edge', 'gate_blocked_raw_winner'):
            self.assertEqual(cpu_log[key], cuda_log[key])
        self.assertAlmostEqual(cpu_log['gate_predicted_advantage_lcb'], cuda_log['gate_predicted_advantage_lcb'], places=5)


if __name__ == '__main__': unittest.main()
