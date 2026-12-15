"""Command-law invariants, independent of the implementation's grouping code."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bafm.belief import Belief, safe_target
from bafm.config import load
from bafm.execution_control import plan_execution, validate_execution
from bafm.execution_mechanism_study import bernoulli_kl, study, write_report
from bafm.flow import PrefixFlow
from classes.utils import MapInfo


class FixedPolicy(torch.nn.Module):
    """Exact categorical root plus deterministic, distinct conditional suffixes."""
    def __init__(self, device='cpu'):
        super().__init__()
        self.start = torch.nn.Parameter(torch.zeros(1, device=device))
        self.sample_counts = []

    def encode(self, features):
        return features

    def logits(self, encoded, state, used):
        return encoded[..., 6].masked_fill(used, -torch.inf)

    def sample(self, features, count, horizon, generator=None, first=None):
        self.sample_counts.append(count)
        if first is None:
            first = torch.multinomial(features[:, 6].softmax(0), count,
                                      replacement=True, generator=generator)
        result = []
        for initial in first.tolist():
            order = [initial]+[i for i in range(len(features)) if i != initial]
            result.append(order[:min(horizon, len(features))])
        return torch.tensor(result, dtype=torch.long, device=features.device)


class CoordinateReward:
    ready = True

    def predict(self, x, prior, cost):
        # Based on executable-edge position and gain, not remote target identity.
        return x[:, 1]*100+x[:, 2]*10, torch.full_like(prior, .2)


class ConstantReward:
    def __init__(self, ready=True):
        self.ready = ready

    def predict(self, x, prior, cost):
        return torch.zeros_like(prior), torch.ones_like(prior)*.3


def scene(invalid_suffix=False):
    location = np.array([2., 2.])
    coords = np.array([[11., 2.], [8., 5.], [2., 6.]])
    paths = [[np.array([5., 2.]), coords[0]],
             [np.array([5., 2.]), coords[1]],
             [np.array([2., 5.]), coords[2]]]
    components = np.array([[100., 3., 3., .1, 0.], [100., 3., 3., .1, 0.],
                           [200., 3., 3., .2, 0.]], dtype=np.float32)
    features = np.zeros((3, 8), dtype=np.float32)
    features[:, :2] = (coords-location)/100
    features[:, 2] = components[:, 0]/1000
    features[:, 3] = [9/100, (3+math.sqrt(18))/100, 4/100]
    features[:, 4] = components[:, 3]
    features[:, 6] = np.log([.2, .3, .5])
    features[:, 7] = components[:, 1]/20
    all_coords = np.vstack([location, coords])
    distances = np.linalg.norm(all_coords[:, None]-all_coords[None, :], axis=-1)
    distances[0, 2] = distances[2, 0] = 3+math.sqrt(18)
    belief = Belief(features, coords, distances, paths, [set(), set(), set()], components)
    grid = np.full((16, 16), 255, dtype=np.uint8)
    if invalid_suffix:
        grid[4, 7] = 127
    return belief, location, MapInfo(grid, 0, 0, 1.)


def cfg(**overrides):
    result = load()
    result.update(radius=0., edge_proposal=True, candidates=4, horizon=2,
                  edge_mixture=.25, edge_tilt=2., edge_kl=.03,
                  execution_kl=True, execution_tail_weight=0., execution_tail_clip=5.)
    result.update(overrides)
    return result


def probabilities(decision, key='execution_action_probs'):
    return {None if action is None else tuple(action): p for action, p in
            zip(decision.diagnostics['execution_actions'], decision.diagnostics[key])}


def draw(policy, belief, location, info, config=None, reward=None, seed=7):
    generator = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
    return plan_execution(policy, belief, reward or CoordinateReward(), config or cfg(),
                          location, info, generator)


class ExecutionControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_complete_route_mapping_not_nominal_first_edge(self):
        b, loc, info = scene(invalid_suffix=True)
        expected = [safe_target(b, i, loc, info, 0.)[1] for i in range(3)]
        self.assertEqual(expected, [0, 2, 2])
        d = draw(FixedPolicy(), b, loc, info, reward=ConstantReward(False))
        self.assertEqual(d.diagnostics['execution_safe_target_map'], expected)
        actual = probabilities(d, 'execution_base_probs')
        # Target 1's nominal first edge is east, but full-route fallback is north.
        self.assertAlmostEqual(actual[(2., 5.)], .8, places=6)
        self.assertAlmostEqual(actual[(5., 2.)], .2, places=6)
        self.assertTrue(validate_execution(d, b, loc, info, 0.))
        self.assertNotEqual(d.executed_index, 1)
        self.assertNotIn(b.coords[1].tolist(), d.selected_sequence)

    def test_fallback_reward_uses_executed_edge_features(self):
        b, loc, info = scene(invalid_suffix=True)
        d = draw(FixedPolicy(), b, loc, info)
        means = probabilities(d, 'execution_immediate_mean')
        # North's actual feature is (dy=.03, gain/1000=.2), so mean is 5.
        # Reusing invalid east target 1 would incorrectly give 1 instead.
        self.assertAlmostEqual(means[(2., 5.)], 5., places=5)
        self.assertAlmostEqual(means[(5., 2.)], 1., places=5)

    def test_all_invalid_is_stop_without_policy_or_reward_prediction(self):
        b, loc, info = scene()
        info.map[2, 3] = info.map[3, 2] = 127
        class ForbiddenPolicy(FixedPolicy):
            def encode(self, features):
                raise AssertionError('STOP must not call the generative policy')
        class ForbiddenReward:
            ready = False
            def predict(self, *args):
                raise AssertionError('STOP must not query hypothetical reward')
        d = draw(ForbiddenPolicy(), b, loc, info, reward=ForbiddenReward())
        self.assertIsNone(d.target); self.assertIsNone(d.executed_index)
        self.assertTrue(d.diagnostics['execution_stop'])
        self.assertEqual(probabilities(d), {None: 1.})
        self.assertEqual(d.diagnostics['execution_candidate_count'], 0)
        self.assertTrue(validate_execution(d, b, loc, info, 0.))

    def test_warmup_exact_reference_and_empirical_propensity(self):
        b, loc, info = scene(invalid_suffix=True)
        policy = FixedPolicy(); generator = torch.Generator().manual_seed(511)
        config = cfg(horizon=1)
        north = 0; repetitions = 800
        for _ in range(repetitions):
            d = plan_execution(policy, b, ConstantReward(False), config, loc, info, generator)
            p = probabilities(d)
            self.assertAlmostEqual(p[(2., 5.)], .75*.8+.25*.5, places=6)
            self.assertEqual(d.diagnostics['execution_action_probs'], d.diagnostics['execution_reference_probs'])
            self.assertAlmostEqual(d.diagnostics['execution_selected_probability'], p[tuple(d.target)], places=12)
            north += np.array_equal(d.target, [2., 5.])
        # Five binomial standard errors: catches argmax/rerank replacing sampling.
        expected = .725
        self.assertLess(abs(north/repetitions-expected), 5*math.sqrt(expected*(1-expected)/repetitions))

    def test_final_kl_bound_and_candidate_budget_at_all_counts(self):
        b, loc, info = scene()
        for count in (1, 4, 16, 64):
            with self.subTest(count=count):
                policy = FixedPolicy()
                d = draw(policy, b, loc, info, cfg(candidates=count))
                p = np.array(d.diagnostics['execution_reference_probs'])
                q = np.array(d.diagnostics['execution_action_probs'])
                divergence = float(np.sum(q*np.log(q/p)))
                self.assertGreater(divergence, 0.)
                self.assertLessEqual(divergence, .03+1e-10)
                self.assertAlmostEqual(divergence, d.diagnostics['execution_kl'], places=10)
                self.assertEqual(policy.sample_counts, [count])
                self.assertEqual(sum(d.diagnostics['execution_candidate_class_counts']), count)
                if count >= len(p):
                    self.assertEqual(d.diagnostics['execution_candidate_class_coverage'], 1.)
                self.assertEqual(d.diagnostics['execution_selected_action'], d.target.tolist())
                self.assertTrue(validate_execution(d, b, loc, info, 0.))

    def test_active_final_distribution_is_sampled_without_best_of_n(self):
        b, loc, info = scene(); policy = FixedPolicy()
        generator = torch.Generator().manual_seed(119)
        config = cfg(candidates=16, horizon=1)
        north = 0; repetitions = 600
        for _ in range(repetitions):
            d = plan_execution(policy, b, CoordinateReward(), config, loc, info, generator)
            expected = probabilities(d)[(2., 5.)]
            north += np.array_equal(d.target, [2., 5.])
        self.assertGreater(expected, .5)
        self.assertLess(abs(north/repetitions-expected), 5*math.sqrt(expected*(1-expected)/repetitions))

    def test_single_candidate_may_execute_unsampled_class_without_extra_generation(self):
        b, loc, info = scene(); found = False
        for seed in range(30):
            policy = FixedPolicy()
            d = draw(policy, b, loc, info, cfg(candidates=1), ConstantReward(False), seed)
            if d.diagnostics['execution_singleton_sequence']:
                found = True
                self.assertEqual(policy.sample_counts, [1])
                self.assertEqual(len(d.selected_sequence), 1)
                self.assertTrue(validate_execution(d, b, loc, info, 0.))
                break
        self.assertTrue(found, 'An unsampled class must retain its nonzero execution probability')

    def test_underflowed_checkpoint_support_still_has_finite_execution_law(self):
        b, loc, info = scene()
        b.features[:, 6] = [1000., -1000., -2000.]
        d = draw(FixedPolicy(), b, loc, info)
        self.assertEqual(probabilities(d, 'execution_base_probs')[(2., 5.)], 0.)
        self.assertGreater(probabilities(d, 'execution_reference_probs')[(2., 5.)], 0.)
        self.assertTrue(np.isfinite(d.diagnostics['execution_base_log_probs']).all())
        self.assertTrue(np.isfinite(d.diagnostics['execution_action_probs']).all())
        self.assertTrue(math.isfinite(d.diagnostics['execution_kl_to_base']))
        self.assertLessEqual(d.diagnostics['execution_kl'], .03)

    def test_seed_reproducibility_and_stale_snapshot_rejection(self):
        b, loc, info = scene(); policy = FixedPolicy()
        a = draw(policy, b, loc, info, seed=9); c = draw(policy, b, loc, info, seed=9)
        np.testing.assert_array_equal(a.target, c.target)
        self.assertEqual(a.selected_sequence, c.selected_sequence)
        self.assertEqual(a.diagnostics, c.diagnostics)
        before = a.target.copy()
        # Even an off-route change invalidates the belief used for the law.
        info.map[14, 14] = 127
        self.assertFalse(validate_execution(a, b, loc, info, 0.))
        np.testing.assert_array_equal(a.target, before)
        info.map[14, 14] = 255
        self.assertTrue(validate_execution(a, b, loc, info, 0.))
        changed = copy.deepcopy(b); changed.features[0, 2] += .01
        self.assertFalse(validate_execution(a, changed, loc, info, 0.))
        self.assertFalse(validate_execution(a, b, loc+np.array([1., 0.]), info, 0.))

    def test_safe_but_substituted_command_and_bad_propensity_are_rejected(self):
        b, loc, info = scene()
        d = draw(FixedPolicy(), b, loc, info)
        other_index = 0 if np.array_equal(d.target, [2., 5.]) else 2
        substituted = copy.deepcopy(d)
        substituted.target = b.paths[other_index][0].copy()
        substituted.executed_index = other_index
        # Both routes are safe, but silently switching changes the sampled law.
        self.assertFalse(validate_execution(substituted, b, loc, info, 0.))
        wrong_propensity = copy.deepcopy(d)
        wrong_propensity.diagnostics['execution_selected_probability'] = 0.
        self.assertFalse(validate_execution(wrong_propensity, b, loc, info, 0.))

    def test_tail_proxy_changes_final_action_law_before_sampling(self):
        b, loc, info = scene()
        # Deterministic suffixes visiting target 0 gain a unique frontier proxy.
        b.frontiers[0] = {(float(i), 0.) for i in range(3)}
        b.features[:, 6] = 0.
        config = cfg(candidates=16, weights=[1., 0., 0., 0., 0.], frontier_area=1.,
                     edge_kl=.2, edge_mixture=1., execution_tail_weight=0.)
        no_tail = draw(FixedPolicy(), b, loc, info, config, ConstantReward(), seed=41)
        config['execution_tail_weight'] = 1.
        tail = draw(FixedPolicy(), b, loc, info, config, ConstantReward(), seed=41)
        self.assertTrue(np.allclose(no_tail.diagnostics['execution_action_probs'], [.5, .5]))
        self.assertFalse(np.allclose(no_tail.diagnostics['execution_action_probs'], tail.diagnostics['execution_action_probs']))
        self.assertGreater(max(tail.diagnostics['execution_tail_values']), 0.)
        self.assertLessEqual(tail.diagnostics['execution_kl'], .2)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda0_real_flow_device_consistency(self):
        b, loc, info = scene()
        policy = PrefixFlow(hidden=16).to('cuda:0')
        d = draw(policy, b, loc, info, cfg(candidates=16))
        self.assertTrue(np.isfinite(d.diagnostics['execution_action_probs']).all())
        self.assertLessEqual(d.diagnostics['execution_kl'], .03)
        self.assertTrue(validate_execution(d, b, loc, info, 0.))


class ExecutionMechanismStudyTests(unittest.TestCase):
    def test_counterexample_transforms_both_reference_and_adapted_laws(self):
        rows = study()
        by_count = {r['candidates']: r for r in rows}
        self.assertLess(by_count[16]['proposal_kl'], .2)
        self.assertGreater(by_count[16]['best_of_n_execution_kl'], .2)
        for r in rows:
            p = 1-.99**r['candidates']; q = 1-.95**r['candidates']
            self.assertAlmostEqual(r['best_of_n_execution_kl'], bernoulli_kl(q, p), places=12)
            self.assertLessEqual(r['best_of_n_execution_kl'], r['iid_joint_kl_bound']+1e-12)
            self.assertLessEqual(r['direct_execution_kl'], .2)
        self.assertAlmostEqual(by_count[1]['best_of_n_execution_kl'], by_count[1]['proposal_kl'])

    def test_analytic_artifacts_are_explicit_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'analytic'
            write_report(out, study())
            self.assertEqual({p.name for p in out.iterdir()}, {'README.md', 'mechanism.json', 'mechanism.csv', 'execution_kl.png'})
            data = json.loads((out/'mechanism.json').read_text(encoding='utf-8'))
            self.assertEqual(data['simulator_episodes'], 0)
            self.assertFalse(data['performance_superiority_established'])
            self.assertIn('synthetic', (out/'README.md').read_text(encoding='utf-8'))
            with self.assertRaises(FileExistsError):
                write_report(out, study())


if __name__ == '__main__':
    unittest.main()
