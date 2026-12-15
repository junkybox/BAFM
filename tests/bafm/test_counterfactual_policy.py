import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bafm.belief import build_belief
from bafm.config import load
from bafm.counterfactual_dataset import _freeze_snapshot
from bafm.counterfactual_policy import FrozenGain
from bafm.counterfactual_predictor import FEATURE_VERSION, GainPredictor
from bafm.reward import RewardModel, score_sequences
from bafm.runner import episode, seed_all
from classes.agent.agent import Agent
from classes.agent.node_manager import NodeManager
from classes.env.env import Env


class FrozenPolicyTests(unittest.TestCase):
    def setUp(self):
        seed_all(7)
        torch.set_num_threads(1)
        self.cfg = load('bafm/configs/cf_pairwise.json')
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg['predictor_dir'] = tmp.name
        for seed in range(3):
            folder = Path(tmp.name) / f'seed_{seed}' / 'pairwise'
            folder.mkdir(parents=True)
            weights = folder / 'best.pt'
            torch.save(dict(mode='pairwise', model_seed=seed, feature_version=FEATURE_VERSION,
                            protocol_sha256='test', hidden=4, model=GainPredictor(4).state_dict()), weights)
            (folder / 'training_metrics.json').write_text(json.dumps(dict(protocol_sha256='test',
                checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())))
        self.env = Env(0, test=True)
        self.info = self.env.belief_info
        self.location = self.env.robot_locations[0].copy()
        manager = NodeManager()
        Agent(0, manager, 'cpu').update_graph(self.info, self.location.copy())
        self.b = build_belief(manager, self.location, self.info, {})

    def scorer(self):
        return FrozenGain(self.cfg, self.info, self.env.sensor_range)

    def check_parity(self, device):
        self.cfg['device'] = device
        scorer = self.scorer()
        snap = _freeze_snapshot(self.b, self.location, self.info, {}, self.cfg, 48,
                                scorer.cache, self.env.sensor_range)
        first = torch.arange(len(self.b.paths), device=device)[:, None]
        scores, gains, upper, count = scorer.score(self.b, first, self.location, self.info)
        self.assertEqual(len(snap['plans']), count)
        self.assertLess(count, len(first))
        self.assertEqual(str(scores.device), device)
        self.assertFalse(scores.requires_grad)
        self.assertTrue(all(not p.requires_grad for model in scorer.models for p in model.parameters()))
        with torch.no_grad():
            args = [torch.as_tensor(x, device=device) for x in
                    (snap['patches'], snap['scalars'], snap['prior_bounds'][:, 1])]
            expected = torch.stack([model(*args) for model in scorer.models]).mean(0).cpu().numpy()
        lookup = {tuple(p['first_edge']): i for i, p in enumerate(snap['plans'])}
        order = [lookup[tuple(path[0])] for path in self.b.paths]
        np.testing.assert_allclose(upper.cpu(), snap['prior_bounds'][order, 1], atol=1e-5)
        np.testing.assert_allclose(gains.cpu(), expected[order], atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(scores.cpu(), expected[order]*.01-snap['costs'][order], atol=1e-5)
        single = scorer.score(self.b, first[:1], self.location, self.info)
        self.assertEqual(single[3], 1)
        torch.testing.assert_close(single[0], scores[:1])

    def test_training_inputs_and_duplicate_edges(self):
        self.check_parity('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda0(self):
        self.check_parity('cuda:0')

    def test_upper_and_tail(self):
        self.cfg = load('bafm/configs/cf_upper.json')
        scorer = self.scorer()
        seq = torch.tensor([[0, 1], [1, 0], [0, 2]])
        scores, gains, upper, _ = scorer.score(self.b, seq, self.location, self.info)
        torch.testing.assert_close(gains, upper)
        proxy, _ = score_sequences(self.b, seq, RewardModel(), self.cfg)
        original, _ = score_sequences(self.b, seq[:, :1], RewardModel(), self.cfg)
        updated, penalty = score_sequences(self.b, seq, None, self.cfg, segment_scores=scores)
        torch.testing.assert_close(updated-scores, proxy-original)
        self.assertFalse(penalty.any())
        self.info.map[self.info.map == 127] = 1
        self.assertTrue((scorer.score(self.b, seq, self.location, self.info)[1] == 0).all())

    def test_corrupt_checkpoint_rejected(self):
        (Path(self.cfg['predictor_dir'])/'seed_0/pairwise/best.pt').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.scorer()

    def test_edge_mixture_matches_control_bank_before_paths_diverge(self):
        variants = [self.cfg, load('bafm/configs/cf_upper.json'), load('bafm/configs/rerank.json')]
        records = [episode(dict(cfg, max_steps=1, edge_proposal=True), 0, 7)[1][0] for cfg in variants]
        self.assertGreater(records[0]['cf_scored_edges'], 1)
        for record in records:
            self.assertEqual(record['edge_proposal_probs'], records[0]['edge_proposal_probs'])
            self.assertEqual(record['candidate_unique_first_edges'], records[0]['cf_scored_edges'])
            self.assertEqual(record['edge_sample_unique'], record['candidate_unique_first_edges'])
            self.assertEqual(record['edge_proposal_kl'], 0.)

    def test_no_online_updates_or_feedback_and_no_misattributed_fallback(self):
        from bafm.belief import safe_target
        def fallback(belief, first, location, info, radius):
            return safe_target(belief, None, location, info, radius)
        with patch('bafm.runner.Adapter', side_effect=AssertionError), patch('bafm.runner.safe_target', fallback):
            summary, trace, _ = episode(dict(self.cfg, max_steps=2), 0, 7)
        self.assertEqual(summary['fallbacks'], 2)
        self.assertEqual(summary['adaptation_seconds'], 0)
        self.assertTrue(all(r['predicted_segment_utility'] is None and r['cf_predicted_gain'] is None
                            for r in trace))
        self.assertEqual(summary['collision_count'], 0)
