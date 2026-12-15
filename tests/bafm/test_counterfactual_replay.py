"""고정 route, observation lag, replay 검증 및 oracle 분리의 회귀 tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bafm.belief import Belief, edge_key
from bafm.counterfactual_replay import construct_audit_bank, replay_episode
from classes.env.sensor import sensor_work
from classes.utils import MapInfo
from parameter import FREE, OCCUPIED, UNKNOWN


def config():
    return dict(radius=0.,speed=1.,weights=[.01,.1,.01,.1,.1],max_frontiers=48)


def belief_fixture():
    coords=np.array([[4.,2.],[5.,2.],[2.,4.]])
    paths=[[np.array([3.,2.]),coords[0]], [np.array([3.,2.]),coords[1]],
           [np.array([2.,3.]),coords[2]]]
    return Belief(np.zeros((3,8),dtype=np.float32),coords,np.zeros((4,4)),paths,
                  [set(),set(),set()],np.zeros((3,5),dtype=np.float32))


class FakeEnv:
    """작은 deterministic sensor fixture; 실제 study의 rollout이 아니다."""
    def __init__(self,index=0,test=True):
        self.ground_truth=np.full((10,10),FREE,dtype=np.uint8)
        self.ground_truth[[0,-1],:]=OCCUPIED;self.ground_truth[:,[0,-1]]=OCCUPIED
        self.cell_size=1.;self.sensor_range=2.;self.belief_origin_x=self.belief_origin_y=0.
        self.robot_locations=np.array([[3.,3.]])
        self.robot_belief=np.full((10,10),UNKNOWN,dtype=np.uint8)
        sensor_work(np.array([3,3]),2,self.robot_belief,self.ground_truth)
        self.belief_info=MapInfo(self.robot_belief,0,0,1.)

    def step(self,target,agent_id):
        self.robot_locations[agent_id]=target
        sensor_work(np.asarray(target,dtype=int),2,self.robot_belief,self.ground_truth)


class FakeAgent:
    def __init__(self,*args,**kwargs):pass
    def update_graph(self,*args,**kwargs):pass


def saved_fixture():
    env=FakeEnv();total=np.count_nonzero(env.ground_truth==FREE)
    initial=np.count_nonzero(env.robot_belief==FREE)/total
    trace=[];distance=0.
    for i,target in enumerate(([4.,3.],[4.,4.],[3.,4.])):
        before=np.count_nonzero(env.robot_belief==FREE);location=env.robot_locations[0].copy()
        distance+=float(np.linalg.norm(np.asarray(target)-location));env.step(target,0)
        now=np.count_nonzero(env.robot_belief==FREE)
        trace.append(dict(step=i,location_before=location.tolist(),executed_target=target,
                          gain=float(now-before),coverage=now/total,distance=distance))
    summary=dict(map_index=0,seed=7,training_maps=False,mode='rerank',steps=len(trace),
                 initial_coverage=initial,coverage=trace[-1]['coverage'])
    coords=np.array([[4.,3.],[3.,4.]])
    belief=Belief(np.zeros((2,8),dtype=np.float32),coords,np.zeros((3,3)),
                  [[coords[0]],[coords[1]]],[set(),set()],np.zeros((2,5),dtype=np.float32))
    return summary,trace,belief


class CounterfactualReplayTests(unittest.TestCase):
    def test_diversified_known_free_routes_and_historical_revisit_cost(self):
        b=belief_fixture();loc=np.array([2.,2.]);info=MapInfo(np.full((12,12),FREE),0,0,1.)
        bank=construct_audit_bank(b,loc,info,{},config(),count=2)
        self.assertEqual({p['frontier_index'] for p in bank},{0,2})
        self.assertEqual(len({tuple(p['first_edge']) for p in bank}),2)
        visited={edge_key(loc,np.array([3.,2.])):1}
        revised=construct_audit_bank(b,loc,info,visited,config(),count=3)
        original=construct_audit_bank(b,loc,info,{},config(),count=3)
        before={p['frontier_index']:p for p in original}
        for p in revised:
            expected=.1 if p['frontier_index'] in (0,1) else 0.
            self.assertAlmostEqual(p['utility_cost']-before[p['frontier_index']]['utility_cost'],expected)

    def test_edge_plan_dedup_and_complete_route_validation(self):
        b=belief_fixture();loc=np.array([2.,2.]);info=MapInfo(np.full((12,12),FREE),0,0,1.)
        bank=construct_audit_bank(b,loc,info,{},config(),count=16,kind='edge')
        self.assertEqual(len(bank),2);self.assertTrue(all(len(p['cells'])==1 for p in bank))
        info.map[2,4]=UNKNOWN
        # Even edge mode must not pretend an unreachable remote target has a valid route.
        bank=construct_audit_bank(b,loc,info,{},config(),count=16,kind='edge')
        self.assertEqual([p['frontier_index'] for p in bank],[2])

    def run_fixture(self,output,summary,trace,belief,**kwargs):
        with patch('bafm.counterfactual_replay.Env',FakeEnv), \
             patch('bafm.counterfactual_replay.Agent',FakeAgent), \
             patch('bafm.counterfactual_replay.build_belief',return_value=belief), \
             patch('bafm.counterfactual_replay._save_visuals',return_value={'test_fixture':True}):
            return replay_episode(config(),summary,trace,output,candidates=2,stride=1,
                                  lags=[1,4],limit_snapshots=1,**kwargs)

    def test_lag_censoring_and_full_replay_despite_snapshot_limit(self):
        summary,trace,belief=saved_fixture()
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'episode'
            report,snapshots=self.run_fixture(output,summary,trace,belief)
            self.assertEqual(report['steps_verified'],3)
            self.assertEqual(report['snapshots'],1)
            self.assertEqual([r['lag'] for r in snapshots[0]['records']],[0,1])
            self.assertEqual(snapshots[0]['censored_lags'],[4])
            self.assertEqual(report['per_lag']['4']['snapshots'],0)
            self.assertEqual(report['per_lag']['4']['censored_snapshots'],1)
            self.assertEqual(snapshots[0]['records'][1]['actual_trajectory_observed_gain_since_snapshot_m2'],trace[0]['gain'])
            self.assertTrue(report['observed_gain_matches'])
            example=json.loads((output/'example.json').read_text(encoding='utf-8'))
            self.assertEqual(example['snapshot_step'],0)
            with np.load(output/'example.npz',allow_pickle=False) as data:
                np.testing.assert_array_equal(data['historical_map'],FakeEnv().robot_belief)
                self.assertIn('observed_map_lag_1',data.files)
                self.assertNotIn('observed_map_lag_4',data.files)

    def test_source_gain_mismatch_fails_closed(self):
        summary,trace,belief=saved_fixture();trace[0]['gain']+=1.
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'observed gain mismatch'):
                self.run_fixture(Path(directory)/'episode',summary,trace,belief)

    def test_oracle_is_only_a_failing_evaluator_not_a_label_repair(self):
        summary,trace,belief=saved_fixture()
        with tempfile.TemporaryDirectory() as directory, \
             patch('bafm.counterfactual_replay._oracle_gains_eval_only',return_value=np.array([-1.,-1.])):
            with self.assertRaisesRegex(ValueError,'Oracle containment failed'):
                self.run_fixture(Path(directory)/'episode',summary,trace,belief)


if __name__=='__main__':unittest.main()
