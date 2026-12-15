"""Edge feedback의 시간 정렬, 실행 label, censoring 및 oracle 분리 검증."""
import unittest
from unittest.mock import patch

import numpy as np

from bafm.belief import Belief
from bafm.counterfactual_dataset import pack_records, replay_episode
from bafm.counterfactual_predictor import extract_inputs
from classes.env.sensor import sensor_work
from classes.utils import MapInfo
from parameter import FREE, UNKNOWN, OCCUPIED


class FixtureEnv:
    def __init__(self,*args,**kwargs):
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


class FixtureAgent:
    def __init__(self,*args,**kwargs):pass
    def update_graph(self,*args,**kwargs):pass


def fixture():
    env=FixtureEnv();denominator=np.count_nonzero(env.ground_truth==FREE)
    initial=np.count_nonzero(env.robot_belief==FREE)/denominator
    trace=[];distance=0.
    for i,target in enumerate(([4.,3.],[4.,4.],[3.,4.],[3.,3.])):
        before=np.count_nonzero(env.robot_belief==FREE);location=env.robot_locations[0].copy()
        distance+=float(np.linalg.norm(np.asarray(target)-location));env.step(target,0)
        now=np.count_nonzero(env.robot_belief==FREE)
        trace.append(dict(step=i,location_before=location.tolist(),executed_target=target,
            gain=float(now-before),coverage=now/denominator,distance=distance))
    summary=dict(map_index=0,seed=7,training_maps=False,mode='rerank',steps=4,
        initial_coverage=initial,coverage=trace[-1]['coverage'])
    coords=np.array([[4.,3.],[4.,4.],[3.,4.],[3.,3.]])
    belief=Belief(np.zeros((4,8),np.float32),coords,np.zeros((5,5)),
        [[p] for p in coords],[set() for _ in coords],np.zeros((4,5),np.float32))
    cfg=dict(radius=0.,speed=1.,weights=[.01,.1,.01,.1,.1],max_frontiers=48)
    return cfg,summary,trace,belief


class CounterfactualDatasetTests(unittest.TestCase):
    def run_fixture(self,trace=None,**kwargs):
        cfg,summary,original,belief=fixture()
        with patch('bafm.counterfactual_dataset.Env',FixtureEnv), \
             patch('bafm.counterfactual_dataset.Agent',FixtureAgent), \
             patch('bafm.counterfactual_dataset.build_belief',return_value=belief):
            return replay_episode(cfg,summary,trace or original,candidates=16,stride=1,lag=4,**kwargs)

    def test_immediate_execution_label_and_fixed_lag_censoring(self):
        records,oracle,report=self.run_fixture()
        self.assertEqual(report['steps_verified'],4)
        self.assertEqual(report['feedback_valid'],1)
        self.assertEqual(report['feedback_censored'],3)
        self.assertEqual([r['feedback_acquisition_step'] for r in records],[4,-1,-1,-1])
        for i,r in enumerate(records):
            self.assertTrue(all(len(p['cells'])==1 for p in r['plans']))
            self.assertAlmostEqual(r['executed_gain'],fixture()[2][i]['gain'])
            self.assertAlmostEqual(r['executed_gain'],oracle[i][r['selected']])
            if i:
                np.testing.assert_array_equal(r['posterior_bounds'],r['prior_bounds'])
        self.assertTrue((records[0]['posterior_bounds'][:,1]<=records[0]['prior_bounds'][:,1]).all())

    def test_numeric_padding_and_oracle_separation(self):
        records,oracle,_=self.run_fixture()
        data=pack_records(records,16)
        self.assertEqual(data['patches'].shape,(4,16,3,33,33))
        self.assertEqual(data['scalars'].shape,(4,16,8))
        self.assertEqual(data['executed_gain'].shape,(4,16))
        self.assertTrue((data['executed_mask'].sum(1)==1).all())
        self.assertFalse(data['valid'][:,4:].any())
        self.assertFalse((data['executed_mask'] & ~data['valid']).any())
        self.assertTrue((data['executed_gain'][~data['executed_mask']]==0).all())
        self.assertFalse(any('oracle' in key for key in data))
        self.assertTrue(all(v.dtype.kind in 'biuf' for v in data.values()))
        self.assertTrue(all('historical' not in r for r in records))

    def test_missing_executed_edge_is_skipped_not_appended(self):
        cfg,summary,trace,belief=fixture()
        belief.paths=belief.paths[1:];belief.coords=belief.coords[1:]
        with patch('bafm.counterfactual_dataset.Env',FixtureEnv), \
             patch('bafm.counterfactual_dataset.Agent',FixtureAgent), \
             patch('bafm.counterfactual_dataset.build_belief',return_value=belief):
            records,oracle,report=replay_episode(cfg,summary,trace,candidates=16,stride=1,lag=4,limit_snapshots=1)
        self.assertEqual(records,[]);self.assertEqual(oracle,[])
        self.assertEqual(report['steps_verified'],4)
        self.assertEqual(report['skipped'][0]['reason'],'executed_edge_absent_from_observation_only_bank')
        self.assertEqual(report['skipped'][0]['candidate_count'],3)

    def test_features_use_frozen_pre_action_map(self):
        captured=[]
        def extract(observed,*args):
            captured.append(observed.copy());return extract_inputs(observed,*args)
        with patch('bafm.counterfactual_predictor.extract_inputs',side_effect=extract):
            records,_,report=self.run_fixture(limit_snapshots=1)
        self.assertEqual(len(captured),1)
        np.testing.assert_array_equal(captured[0],FixtureEnv().robot_belief)
        self.assertEqual(report['steps_verified'],4)
        self.assertEqual(records[0]['step'],0)

    def test_actual_gain_mismatch_fails_even_without_oracle(self):
        trace=fixture()[2];trace[2]['gain']+=1.
        with self.assertRaisesRegex(ValueError,'observed gain mismatch'):
            self.run_fixture(trace=trace,oracle=False)

    def test_oracle_disagreement_fails_without_label_repair(self):
        with patch('bafm.counterfactual_dataset._oracle_gains_eval_only',return_value=np.full(4,999.)):
            with self.assertRaisesRegex(ValueError,'Executed immediate gain and edge oracle differ'):
                self.run_fixture()


if __name__=='__main__':unittest.main()
