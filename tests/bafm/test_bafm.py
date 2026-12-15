import itertools
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from bafm.flow import PrefixFlow
from bafm.reward import utility, event_weights, RewardModel
from bafm.belief import Belief, build_belief, segment_safe, safe_target
from bafm.config import load
from bafm.adaptation import Adapter
from classes.utils import MapInfo


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); torch.set_num_threads(1)

    def exercise(self, device):
        model = PrefixFlow(hidden=16).to(device)
        x = torch.randn(4,8,device=device)
        samples = model.sample(x, 64, 9)
        self.assertEqual(samples.shape, (64,4))
        self.assertTrue(all(len(set(s))==4 for s in samples.cpu().tolist()))
        batch = x[None].expand(64,-1,-1)
        loss = -model(batch,samples).mean(); loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        perms = torch.tensor(list(itertools.permutations(range(4))),device=device)
        total = model(x[None].expand(24,-1,-1),perms).exp().sum()
        self.assertAlmostEqual(float(total), 1., places=5)
        self.assertEqual(model.sample(x[:0],3,4).shape,(3,0))
        with self.assertRaises(ValueError): model(x[None], torch.tensor([[0,0]],device=device))

    def test_cpu(self): self.exercise('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda0(self): self.exercise('cuda:0')

    def test_permutation_equivariance(self):
        model = PrefixFlow(); x=torch.randn(4,8); order=torch.tensor([2,0,3,1])
        seq=torch.tensor([[0,3,1]]); inverse=torch.argsort(order)
        self.assertTrue(torch.allclose(model(x[None],seq),model(x[order][None],inverse[seq]),atol=1e-6))

    def test_seed_and_rate(self):
        model=PrefixFlow(); x=torch.randn(8,8)
        torch.manual_seed(7); a=model.sample(x,10,3)
        torch.manual_seed(7); b=model.sample(x,10,3)
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(model.jump_rate(1,4,.5),6)

    def test_utility_weights(self):
        x=torch.tensor([[10.,2.,3.,.5,4.]])
        self.assertEqual(float(utility(x,[1,1,1,2,1])),0.)
        w,ess,ok=event_weights(torch.zeros(10),torch.ones(10))
        self.assertAlmostEqual(float(w.sum()),1.,places=6); self.assertTrue(ok)
        self.assertAlmostEqual(ess,10.,places=4)
        w,_,_=event_weights(torch.tensor([-1e9,1e9]),torch.ones(2))
        self.assertTrue(torch.isfinite(w).all())

    def test_fallback_and_unknown(self):
        grid=np.full((8,8),255); info=MapInfo(grid,0,0,1.)
        self.assertTrue(segment_safe(np.array([1,1]),np.array([5,5]),info))
        grid[5,5]=127
        self.assertFalse(segment_safe(np.array([1,1]),np.array([5,5]),info))
        grid[5,5]=255; grid[1,2]=1
        self.assertFalse(segment_safe(np.array([1,1]),np.array([2,2]),info))
        b=Belief(np.zeros((2,8)),np.array([[5,1],[1,5]]),np.array([[0,4,4],[4,0,8],[4,8,0]]),
                 [[np.array([5,1])],[np.array([1,5])]], [set(),set()],np.zeros((2,5)))
        target,index,fallback=safe_target(b,0,np.array([1,1]),info,0)
        self.assertEqual(index,1); self.assertTrue(fallback)
        grid[2,1]=1
        self.assertIsNone(safe_target(b,99,np.array([1,1]),info,0)[0])

    def test_adaptation_and_rollback(self):
        cfg=load(); cfg.update(adapt_frequency=1, min_feedback=16, hidden=16, adapt_steps=4,
                              max_log_change=10., horizon=2, rollback_window=2, rollback_drop=.1)
        policy=PrefixFlow(hidden=16); reward=RewardModel(); adapter=Adapter(policy,reward,cfg)
        for i in range(60):
            x=torch.randn(8); adapter.observe(x, float(x[0]*2))
        feats=np.random.default_rng(4).normal(size=(4,8)).astype('float32')
        b=Belief(feats,np.zeros((4,2)),np.ones((5,5)),[[]]*4,[set()]*4,np.ones((4,5),dtype='float32'))
        old={k:v.clone() for k,v in policy.state_dict().items()}
        result=adapter.update(b,1)
        self.assertTrue(result['reward_ready']); self.assertTrue(result['adapt_accepted'])
        self.assertGreater(result['log_probability_change'],0)
        self.assertTrue(any(not torch.equal(old[k],v) for k,v in policy.state_dict().items()))
        snapshot=adapter.saved
        adapter.restore(snapshot)
        self.assertTrue(all(torch.equal(old[k],v) for k,v in policy.state_dict().items()))
        cfg['mode']='rerank'
        result=adapter.update(b,2)
        self.assertNotIn('adapt_accepted',result)
        adapter.reference = 0.
        adapter.since_update = [-100., -100.]
        result = adapter.update(b,3)
        self.assertTrue(result['realized_rollback'])
        self.assertTrue(all(torch.equal(old[k],v) for k,v in policy.state_dict().items()))
        self.assertTrue(all(torch.equal(old[k],v) for k,v in adapter.base.state_dict().items()))

    def test_belief_excludes_disconnected_and_reindexes(self):
        grid=np.full((9,9),255); info=MapInfo(grid,0,0,1.)
        coords=[np.array([1.,1.]),np.array([1.,4.]),np.array([7.,7.])]
        nodes=[SimpleNamespace(coords=p, utility=2, observable_frontiers={(float(p[0]),float(p[1]))},
                               neighbor_list=[p]) for p in coords]
        nodes[0].neighbor_list.append(coords[1]); nodes[1].neighbor_list.append(coords[0])
        manager=SimpleNamespace(nodes_dict=[SimpleNamespace(data=n) for n in nodes])
        b=build_belief(manager,coords[0],info,{},radius=0.)
        self.assertEqual(len(b.features),1)
        self.assertTrue(np.array_equal(b.coords[0],coords[1]))
        self.assertTrue(np.isfinite(b.distances).all())
        grid[3,1]=127
        b=build_belief(manager,coords[0],info,{},radius=0.)
        self.assertEqual(b.features.shape,(0,8))

    def test_reward_feedback_gate_and_single_sample_online(self):
        reward=RewardModel()
        self.assertFalse(reward.fit([])['reward_ready'])
        cfg=load(); cfg.update(mode='online',adapt_frequency=1,adapt_samples=1,min_feedback=16)
        model=PrefixFlow(); adapter=Adapter(model,reward,cfg)
        for i in range(40):
            x=torch.randn(8); adapter.observe(x,float(x[0]))
        b=Belief(np.random.default_rng(2).normal(size=(3,8)).astype('float32'),np.zeros((3,2)),
                 np.ones((4,4)),[[]]*3,[set()]*3,np.ones((3,5),dtype='float32'))
        result=adapter.update(b,1)
        self.assertTrue(result['reward_ready'])
        self.assertTrue(np.isfinite(result['log_probability_change']))


if __name__=='__main__': unittest.main()
