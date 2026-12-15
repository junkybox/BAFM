"""대규모 replay의 고정 sampling, shard commit, provenance 및 resume 검증."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from bafm.counterfactual_large import (collect_job, object_hash, select_jobs, sha,
    snapshot_indices, verify_completed, _copy_gif, _new_source,
    capture_training_request, verify_training_request)
from bafm.counterfactual_dataset import replay_episode
from test_counterfactual_dataset import fixture, FixtureEnv, FixtureAgent


def plan_fixture():
    jobs=[]
    for partition,index in [('train',0),('train',1),('train',2),('validation',3),('test',4)]:
        directory='maps_test' if partition=='test' else 'maps_train'
        jobs.append(dict(episode_id=len(jobs),partition=partition,
            source_kind='new' if partition=='test' else 'saved',map_directory=directory,
            map_index=index,map_id=index+(1000000 if partition=='test' else 0),
            layout_sha256='layout_'+str(0 if index==1 else index),file_sha256='map_'+str(index)))
    return dict(schema='counterfactual_episode_plan_v1',snapshot_limit=8,feedback_lag=4,candidates=16,
        expected_episodes=dict(train=3,validation=1,test=1),jobs=jobs)


class CounterfactualLargeTests(unittest.TestCase):
    def test_uniform_snapshot_schedule_covers_entire_episode(self):
        result=snapshot_indices(126,8)
        self.assertEqual(result[0],0);self.assertEqual(result[-1],125)
        self.assertEqual(len(set(result)),8)
        self.assertTrue(all(17<=b-a<=18 for a,b in zip(result[:-1],result[1:])))
        self.assertEqual(snapshot_indices(3,8),[0,1,2]);self.assertEqual(snapshot_indices(0,8),[])

    def test_integration_limits_select_distinct_layouts_and_production_rejects_short_plan(self):
        plan=plan_fixture()
        self.assertEqual([j['episode_id'] for j in select_jobs(plan,True,1)],[0,3,4])
        with self.assertRaisesRegex(ValueError,'5000'):select_jobs(plan)
        with self.assertRaisesRegex(ValueError,'requires --integration'):select_jobs(plan,False,1)

    def test_layout_leak_and_namespaced_map_collision_fail(self):
        plan=plan_fixture();plan['jobs'][-1]['layout_sha256']=plan['jobs'][0]['layout_sha256']
        with self.assertRaisesRegex(ValueError,'layouts cross'):select_jobs(plan,True)
        plan=plan_fixture();plan['jobs'][-1]['map_id']=4
        with self.assertRaisesRegex(ValueError,'folder namespace'):select_jobs(plan,True)

    def test_snapshot_steps_control_only_sampling_not_full_replay(self):
        cfg,summary,trace,belief=fixture()
        with patch('bafm.counterfactual_dataset.Env',FixtureEnv), \
             patch('bafm.counterfactual_dataset.Agent',FixtureAgent), \
             patch('bafm.counterfactual_dataset.build_belief',return_value=belief):
            rows,oracle,report=replay_episode(cfg,summary,trace,oracle=False,snapshot_steps=[0,3])
            self.assertEqual([r['step'] for r in rows],[0,3]);self.assertEqual(oracle,[])
            self.assertEqual(report['steps_verified'],4)
            self.assertEqual(report['requested_snapshot_steps'],[0,3])
            self.assertEqual([r['feedback_valid'] for r in rows],[True,False])
            with self.assertRaisesRegex(ValueError,'Snapshot steps'):
                replay_episode(cfg,summary,trace,snapshot_steps=[4])

    def test_gif_copy_does_not_share_mutable_inode(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source.gif';target=Path(temp)/'gifs'/'copy.gif'
            Image.new('RGB',(4,4),'red').save(source)
            original=source.read_bytes();_copy_gif(source,target)
            self.assertNotEqual(source.stat().st_ino,target.stat().st_ino)
            target.write_bytes(b'changed')
            self.assertEqual(source.read_bytes(),original)
            with self.assertRaisesRegex(ValueError,'differs'):_copy_gif(source,target)

    def test_new_source_rejects_changed_controller_before_cache_or_rollout(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config=root/'classical.json'
            config.write_text('{"mode":"classical"}',encoding='utf-8')
            job=dict(episode_id=9000,config_path=str(config),config_sha256=sha(config))
            config.write_text('{"mode":"rerank"}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'controller config changed'):
                _new_source(job,root)

    def test_training_request_is_immutable_and_rechecked_after_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'bafm').mkdir();run=root/'run';run.mkdir()
            config=root/'production.json';config.write_text('{"epochs":200}',encoding='utf-8')
            trainer=root/'bafm'/'counterfactual_train.py';trainer.write_text('# frozen trainer\n',encoding='utf-8')
            reader=root/'bafm'/'counterfactual_data.py';reader.write_text('# frozen reader\n',encoding='utf-8')
            with patch('bafm.counterfactual_large.PROJECT_ROOT',root):
                request=capture_training_request(run,config)
                recorded=(run/'training_request.json').read_bytes()
                self.assertEqual(capture_training_request(run,config),request)
                self.assertEqual((run/'training_request.json').read_bytes(),recorded)
                verify_training_request(run,request)
                config.write_text('{"epochs":2}',encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'Hash mismatch'):
                    verify_training_request(run,request)
                with self.assertRaisesRegex(ValueError,'training request changed'):
                    capture_training_request(run,config)
                config.write_text('{"epochs":200}',encoding='utf-8')
                reader.write_text('# changed reader\n',encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'Hash mismatch'):
                    verify_training_request(run,request)
                self.assertEqual((run/'training_request.json').read_bytes(),recorded)

    def test_saved_episode_shard_commit_cache_and_tamper_rejection_without_oracle(self):
        cfg,summary,trace,belief=fixture();cfg['mode']='classical'
        summary.update(training_maps=True,partition='train',episode_id=17,map_file='fixture.png',mode='classical')
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);maps=base/'maps_train';maps.mkdir();(maps/'fixture.png').write_bytes(b'fixture-map')
            source=base/'source';source.mkdir();run=base/'run';(run/'dataset').mkdir(parents=True)
            paths={name:source/file for name,file in [('summary_path','episodes.jsonl'),('config_path','config.json'),
                                                     ('trace_path','trace.json'),('gif_path','original.gif')]}
            paths['summary_path'].write_text(json.dumps(summary)+'\n',encoding='utf-8')
            paths['config_path'].write_text(json.dumps(cfg),encoding='utf-8')
            paths['trace_path'].write_text(json.dumps(trace),encoding='utf-8')
            Image.new('RGB',(4,4),'red').save(paths['gif_path'])
            job=dict(episode_id=17,partition='train',source_kind='saved',map_directory='maps_train',
                map_index=0,map_id=0,map_path=str(maps/'fixture.png'),layout_sha256='layout_fixture',
                file_sha256=sha(maps/'fixture.png'),seed=7,**{k:str(v) for k,v in paths.items()},
                source_sha256={str(p):sha(p) for p in paths.values()})
            def project(value):
                path=Path(value);return path if path.is_absolute() else base/path
            with patch('bafm.counterfactual_large.project_path',side_effect=project), \
                 patch('bafm.counterfactual_dataset.Env',FixtureEnv), \
                 patch('bafm.counterfactual_dataset.Agent',FixtureAgent), \
                 patch('bafm.counterfactual_dataset.build_belief',return_value=belief), \
                 patch('bafm.counterfactual_dataset._oracle_gains_eval_only',side_effect=AssertionError('oracle accessed')):
                row=collect_job((job,str(run),8,4,16))
                self.assertFalse(row['cached']);self.assertEqual(row['rows'],4)
                self.assertNotIn('oracle',row)
                directory=run/'dataset'/'episodes'/'000017'
                with np.load(directory/'train_data.npz',allow_pickle=False) as arrays:
                    self.assertTrue((arrays['episode_id']==17).all());self.assertTrue((arrays['source_id']==17).all())
                    self.assertTrue((arrays['map_index']==0).all());self.assertTrue((arrays['map_local_index']==0).all())
                with patch('bafm.counterfactual_large.replay_episode',side_effect=AssertionError('replayed completed shard')):
                    cached=collect_job((job,str(run),8,4,16));self.assertTrue(cached['cached'])
                (directory/'train_data.npz').write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError,'Hash mismatch'):
                    collect_job((job,str(run),8,4,16))


if __name__=='__main__':unittest.main()
