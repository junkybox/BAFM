import unittest
from types import SimpleNamespace
import numpy as np
import torch

from bafm.belief import Belief
from bafm.edge_proposal import conditioned_distribution, edge_features, sample_edges
from bafm.flow import PrefixFlow


def belief():
    components = np.array([[100., 4., 4., .2, 0.], [100., 4., 4., .2, 0.],
                           [200., 4., 4., .3, 0.]], dtype=np.float32)
    features = np.array([[.08, 0., .1, .08, .2, 0., .4, .2],
                         [.12, 0., .1, .12, .2, 0., .9, .2],
                         [0., .08, .2, .08, .3, 0., .5, .2]], dtype=np.float32)
    return Belief(features, np.array([[8., 0.], [12., 0.], [0., 8.]]),
                  np.ones((4, 4)), [[np.array([4., 0.])], [np.array([4., 0.])],
                                     [np.array([0., 4.])]], [set(), set(), set()], components)


def config():
    return dict(edge_mixture=.25, edge_tilt=2., edge_kl=.2, mode='bafm',
                horizon=3, weights=[.01, .1, .01, .1, .1], quantile=.75)


class EdgeProposalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)

    def test_constant_event_preserves_reference(self):
        p = torch.tensor([.8, .1, .1], dtype=torch.float64)
        q, kl, tilt = conditioned_distribution(p, torch.ones(3)*.2, 2., .2)
        self.assertTrue(torch.allclose(p, q))
        self.assertLess(kl, 1e-12)

    def test_kl_budget_and_event_law(self):
        p = torch.tensor([.9, .1], dtype=torch.float64)
        event = torch.tensor([.1, .9], dtype=torch.float64)
        q, kl, tilt = conditioned_distribution(p, event, 2., 10.)
        expected = p*event.square(); expected /= expected.sum()
        self.assertTrue(torch.allclose(q, expected))
        q, kl, tilt = conditioned_distribution(p, event, 10., .03)
        self.assertLessEqual(kl, .03)
        self.assertGreater(kl, .02999)
        self.assertGreater(q[1], p[1])
        self.assertLess(tilt, 10.)

    def test_zero_budget_and_extreme_events(self):
        p = torch.tensor([.99, .01], dtype=torch.float64)
        event = torch.tensor([0., 1.], dtype=torch.float64)
        q, _, tilt = conditioned_distribution(p, event, 100., 0.)
        self.assertTrue(torch.equal(q, p)); self.assertEqual(tilt, 0.)
        q, kl, _ = conditioned_distribution(p, event, 100., .2)
        self.assertTrue(torch.isfinite(q).all()); self.assertLessEqual(kl, .2)
        self.assertAlmostEqual(float(q.sum()), 1.)

    def test_shared_edge_reward_features(self):
        b = belief(); original = b.features.copy(); x = edge_features(b)
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(original, b.features)
        self.assertAlmostEqual(float(x[0, 0]), .04, places=6)
        self.assertEqual(x[0, 6], 0.)

    def test_sampling_determinism_masking_and_mixture(self):
        p = PrefixFlow(hidden=16); b = belief(); cfg = config()
        reward = SimpleNamespace(ready=False)
        a, da = sample_edges(p, b, reward, cfg, 100, torch.Generator().manual_seed(8))
        c, dc = sample_edges(p, b, reward, cfg, 100, torch.Generator().manual_seed(8))
        self.assertTrue(torch.equal(a, c)); self.assertEqual(da, dc)
        self.assertEqual(a.shape, (100, 3))
        self.assertTrue(all(len(set(row)) == 3 for row in a.tolist()))
        self.assertEqual(da['edge_groups'], 2)
        self.assertGreaterEqual(min(da['edge_reference_probs']), .25/2-1e-7)
        self.assertEqual(da['edge_proposal_kl'], 0.)

    def test_validation_gate_and_active_tilt(self):
        p = PrefixFlow(hidden=16); b = belief(); cfg = config()
        class Reward:
            ready = True
            def predict(self, x, prior, cost):
                return x[:, 0]*100, torch.ones(len(x))*.2
        _, active = sample_edges(p, b, Reward(), cfg, 100, torch.Generator().manual_seed(7))
        self.assertGreater(active['edge_proposal_kl'], 0.)
        self.assertLessEqual(active['edge_proposal_kl'], cfg['edge_kl'])
        cfg['mode'] = 'rerank'
        _, frozen = sample_edges(p, b, Reward(), cfg, 100, torch.Generator().manual_seed(7))
        self.assertEqual(frozen['edge_proposal_probs'], frozen['edge_reference_probs'])

    def test_permutation_preserves_edge_distribution(self):
        p = PrefixFlow(hidden=16); b = belief(); cfg = config()
        reward = SimpleNamespace(ready=False)
        _, original = sample_edges(p, b, reward, cfg, 10, torch.Generator().manual_seed(7))
        permutation = [2, 1, 0]
        reordered = Belief(b.features[permutation], b.coords[permutation], b.distances,
                           [b.paths[i] for i in permutation],
                           [b.frontiers[i] for i in permutation], b.segment_components[permutation])
        _, changed = sample_edges(p, reordered, reward, cfg, 10, torch.Generator().manual_seed(7))
        np.testing.assert_allclose(original['edge_proposal_probs'], changed['edge_proposal_probs'], atol=1e-7)
        np.testing.assert_allclose(edge_features(b)[permutation], edge_features(reordered), atol=1e-7)

    def test_globally_underflowed_group_can_still_be_sampled(self):
        class SaturatedPolicy(PrefixFlow):
            def logits(self, encoded, state, used):
                scores = encoded.new_tensor([10000., 9999., -10000.])
                return scores.expand(len(state), -1).masked_fill(used, -torch.inf)
        p = SaturatedPolicy(hidden=16); b = belief(); cfg = config()
        sequence, diagnostics = sample_edges(p, b, SimpleNamespace(ready=False), cfg,
                                              1000, torch.Generator().manual_seed(7))
        self.assertTrue(torch.isfinite(sequence).all())
        self.assertGreater(int((sequence[:, 0] == 2).sum()), 80)
        self.assertLess(int((sequence[:, 0] == 2).sum()), 170)
        self.assertTrue(all(len(set(row)) == 3 for row in sequence.tolist()))


if __name__ == '__main__': unittest.main()
