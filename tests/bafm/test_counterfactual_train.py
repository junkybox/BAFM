import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bafm.counterfactual_predictor import FEATURE_VERSION
from bafm.counterfactual_data import ShardedData
import bafm.counterfactual_train as trainer
from bafm.counterfactual_train import (MODES, evaluate_completed, load_training,
                                       prediction_metrics, run, validate_config)


def fixture(directory):
    b,n=6,3
    patches=np.zeros((b,n,3,33,33),np.float32);patches[:,:,2]=1.
    prior_upper=np.tile([100.,80.,60.],(b,1))
    oracle=np.tile([10.,30.,50.],(b,1))
    executed=np.zeros((b,n),bool);executed[:,0]=True
    actual=np.zeros((b,n));actual[:,0]=oracle[:,0]
    prior=np.stack([np.zeros_like(prior_upper),prior_upper],axis=-1)
    posterior=np.stack([oracle-5,oracle+5],axis=-1)
    feedback=np.array([True,False,True,False,True,False])
    posterior[~feedback]=prior[~feedback]
    data=dict(patches=patches,scalars=np.zeros((b,n,8),np.float32),prior_upper=prior_upper,
        prior_bounds=prior,posterior_bounds=posterior,costs=np.zeros((b,n)),
        valid=np.ones((b,n),bool),executed_mask=executed,executed_gain=actual,
        feedback_valid=feedback,source_id=np.zeros(b,np.int64),map_index=np.repeat([0,1,2],2),
        seed=np.full(b,7,np.int64),step=np.tile([0,1],3),
        feedback_acquisition_step=np.where(feedback,4,-1))
    directory.mkdir()
    np.savez_compressed(directory/'train_data.npz',**data)
    np.savez_compressed(directory/'oracle_eval.npz',oracle_gain=oracle,
        **{k:data[k] for k in ('source_id','map_index','seed','step','valid')})
    manifest=dict(complete=True,plan_kind='edge',feature_version=FEATURE_VERSION,scalar_dimension=8,
        feedback_lag=4,gain_weight=.01,
        layouts={str(i):dict(layout_sha256=f'layout_{i}') for i in range(3)},
        files_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                      for name in ('train_data.npz','oracle_eval.npz')})
    (directory/'manifest.json').write_text(json.dumps(manifest))
    cfg=dict(purpose='development_map_integration_only',epochs=2,batch_size=2,hidden=8,
        torch_threads=1,learning_rate=.001,gradient_clip=5.,interval_weight=1.,pair_weight=.1,
        model_seeds=[0],modes=list(MODES),map_split={'train':[0],'validation':[1],'test':[2]})
    return cfg,data,oracle


def sharded_fixture(directory):
    legacy=directory.parent/'legacy_fixture'
    cfg,data,oracle=fixture(legacy);directory.mkdir()
    episodes=[]
    for eid,part in enumerate(('train','validation','test')):
        path=directory/'episodes'/f'{eid:06d}';path.mkdir(parents=True)
        rows=slice(2*eid,2*eid+2);values={key:value[rows].copy() for key,value in data.items()}
        values['source_id'][:]=eid;values['episode_id']=np.full(2,eid,np.int64)
        values['map_local_index']=np.full(2,eid,np.int64)
        np.savez_compressed(path/'train_data.npz',**values)
        episode=dict(episode_id=eid,partition=part,map_id=eid,map_local_index=eid,
            layout_sha256=f'layout_{eid}',rows=2,shard=str((path/'train_data.npz').relative_to(directory)),
            shard_sha256=hashlib.sha256((path/'train_data.npz').read_bytes()).hexdigest())
        if part=='test':
            np.savez_compressed(path/'oracle_eval.npz',oracle_gain=oracle[rows],
                **{key:values[key] for key in ('source_id','map_index','seed','step','episode_id','valid')})
            episode.update(oracle=str((path/'oracle_eval.npz').relative_to(directory)),
                oracle_sha256=hashlib.sha256((path/'oracle_eval.npz').read_bytes()).hexdigest())
        episodes.append(episode)
    manifest=dict(schema='counterfactual_shards_v1',complete=True,integration=True,plan_kind='edge',
        feature_version=FEATURE_VERSION,scalar_dimension=8,gain_weight=.01,feedback_lag=4,plan_sha256='fixture_plan',
        expected_episodes=dict(train=1,validation=1,test=1),
        split_layouts={part:[f'layout_{eid}'] for eid,part in enumerate(('train','validation','test'))},episodes=episodes)
    (directory/'manifest.json').write_text(json.dumps(manifest))
    cfg.pop('map_split');cfg.update(purpose='layout_diversity_integration',cache_shards=1,block_shards=1,
        min_training_episodes=1,min_validation_episodes=1,min_test_episodes=1)
    return cfg,manifest


class CounterfactualTrainTests(unittest.TestCase):
    def test_loader_does_not_open_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,_,_=fixture(dataset)
            (dataset/'oracle_eval.npz').unlink()
            data,_,split=load_training(dataset,cfg)
            self.assertEqual(len(data['patches']),6)
            np.testing.assert_array_equal(split['test'],[4,5])

    def test_layout_leak_and_censoring_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,data,_=fixture(dataset)
            manifest=json.loads((dataset/'manifest.json').read_text())
            manifest['layouts']['2']['layout_sha256']='layout_0'
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'layout leakage'):load_training(dataset,cfg)
            manifest['layouts']['2']['layout_sha256']='layout_2'
            data['feedback_acquisition_step'][0]=3
            np.savez_compressed(dataset/'train_data.npz',**data)
            manifest['files_sha256']['train_data.npz']=hashlib.sha256((dataset/'train_data.npz').read_bytes()).hexdigest()
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'censoring'):load_training(dataset,cfg)

    def test_oracle_rejected_before_job_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,_,_=fixture(dataset)
            (dataset/'oracle_eval.npz').unlink()
            with self.assertRaisesRegex(ValueError,'all training jobs'):
                evaluate_completed(dataset,Path(temporary)/'out',cfg,[])

    def test_oracle_field_in_training_and_fractional_identity_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,data,_=fixture(dataset)
            manifest=json.loads((dataset/'manifest.json').read_text())
            def replace_arrays(values):
                np.savez_compressed(dataset/'train_data.npz',**values)
                manifest['files_sha256']['train_data.npz']=hashlib.sha256((dataset/'train_data.npz').read_bytes()).hexdigest()
                (dataset/'manifest.json').write_text(json.dumps(manifest))
            replace_arrays(dict(data,oracle_gain=np.zeros((6,3))))
            with self.assertRaisesRegex(ValueError,'Oracle fields'):load_training(dataset,cfg)
            data['step']=data['step'].astype(float)+.5
            replace_arrays(data)
            with self.assertRaisesRegex(ValueError,'integer identity'):load_training(dataset,cfg)

    def test_oracle_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,data,oracle=fixture(dataset)
            manifest=json.loads((dataset/'manifest.json').read_text())
            values={k:data[k].copy() for k in ('source_id','map_index','seed','step','valid')}
            values['map_index']=values['map_index'][::-1]
            np.savez_compressed(dataset/'oracle_eval.npz',oracle_gain=oracle,**values)
            manifest['files_sha256']['oracle_eval.npz']=hashlib.sha256((dataset/'oracle_eval.npz').read_bytes()).hexdigest()
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            completed=[dict(model_seed=0,mode=mode) for mode in MODES]
            with self.assertRaisesRegex(ValueError,'Oracle alignment'):
                evaluate_completed(dataset,Path(temporary)/'out',cfg,completed)

    def test_metrics_utility_cost_and_ties(self):
        data=dict(valid=np.array([[True,True,True]]),costs=np.array([[0.,2.,0.]]),
            executed_mask=np.array([[True,False,False]]),executed_gain=np.array([[10.,0.,0.]]),
            source_id=np.array([0]),map_index=np.array([2]),seed=np.array([7]),step=np.array([0]))
        oracle=np.array([[10.,30.,50.]])
        # Cost makes candidate1 unattractive despite its raw gain; predictor picks0.
        result,rows=prediction_metrics(np.array([[40.,100.,20.]]),oracle,data,np.array([0]),.01)
        self.assertEqual(rows[0]['selected_index'],0)
        self.assertAlmostEqual(result['mean_oracle_utility_regret'],.4)
        self.assertEqual(result['comparable_utility_pairs'],3)

    def test_cpu_end_to_end_same_initialization_schedule_and_oracle_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'dataset';cfg,_,_=fixture(dataset)
            config=root/'config.json';config.write_text(json.dumps(cfg))
            output=root/'output'
            args=argparse.Namespace(dataset=str(dataset),output=str(output),config=str(config),devices=['cpu'],integration=True)
            original_read=Path.read_bytes;oracle_reads=[]
            def guarded_read(path):
                if path.name=='oracle_eval.npz':
                    oracle_reads.append(str(path))
                    self.assertTrue(all((output/'seed_0'/mode/'best.pt').exists() for mode in MODES))
                    self.assertTrue(all((output/'seed_0'/mode/'predictions_test.npz').exists() for mode in MODES))
                return original_read(path)
            with patch.object(Path,'read_bytes',guarded_read),patch('bafm.counterfactual_train.save_plots'):
                report=run(args)
            self.assertEqual(len(oracle_reads),1)
            self.assertEqual(len(report['training']),3)
            self.assertEqual(len({r['initial_state_sha256'] for r in report['training']}),1)
            self.assertEqual(len({r['batch_schedule_sha256'] for r in report['training']}),1)
            self.assertEqual({r['optimizer_steps'] for r in report['training']},{2})
            self.assertTrue((output/'evaluation_summary.csv').exists())
            self.assertEqual(json.loads((output/'status.json').read_text())['stage'],'complete')
            with self.assertRaises(FileExistsError):run(args)

    def test_integration_and_config_guards(self):
        with self.assertRaisesRegex(ValueError,'integration'):
            run(argparse.Namespace(integration=False))
        with tempfile.TemporaryDirectory() as temporary:
            cfg,_,_=fixture(Path(temporary)/'dataset')
            cfg['map_split']['test']=[0]
            with self.assertRaisesRegex(ValueError,'disjoint'):validate_config(cfg)

    def test_shards_bounded_cache_schedule_and_no_training_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'dataset';cfg,manifest=sharded_fixture(dataset)
            (dataset/manifest['episodes'][-1]['oracle']).unlink()
            reader=ShardedData(dataset,1)
            first=[(b['episode_id'].tolist(),b['step'].tolist()) for b in reader.iter_batches('train',1,seed=2,epoch=9,shuffle=True,block_shards=1)]
            second=[(b['episode_id'].tolist(),b['step'].tolist()) for b in reader.iter_batches('train',1,seed=2,epoch=9,shuffle=True,block_shards=1)]
            self.assertEqual(first,second);self.assertEqual(sorted(row[1][0] for row in first),[0,1])
            reader.metadata('validation');reader.metadata('test')
            self.assertEqual(reader.peak_cached_shards,1)
            self.assertEqual(len(reader.cache),1)
            self.assertFalse(next(iter(reader.cache.values()))['patches'].flags.writeable)

    def test_shard_manifest_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset=Path(temporary)/'dataset';cfg,manifest=sharded_fixture(dataset)
            manifest['expected_episodes']['train']=2
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Expected episode counts'):ShardedData(dataset)
            manifest['expected_episodes']['train']=1;manifest['episodes'][0]['oracle']='unexpected.npz'
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Only test'):ShardedData(dataset)
            del manifest['episodes'][0]['oracle'];manifest['episodes'][0]['shard_sha256']='bad'
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'checksum'):ShardedData(dataset).load(0)

    def test_shard_end_to_end_oracle_after_all_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'dataset';cfg,manifest=sharded_fixture(dataset)
            config=root/'config.json';config.write_text(json.dumps(cfg));output=root/'output'
            args=argparse.Namespace(dataset=str(dataset),output=str(output),config=str(config),devices=['cpu'],integration=True,production=False,resume=False)
            read=Path.read_bytes;oracle_reads=[]
            def guarded(path):
                if path.name=='oracle_eval.npz':
                    oracle_reads.append(path)
                    self.assertTrue(all((output/'seed_0'/mode/'training_metrics.json').exists() for mode in MODES))
                return read(path)
            with patch.object(Path,'read_bytes',guarded),patch.object(trainer,'save_plots'):
                report=run(args)
            self.assertEqual(len(oracle_reads),1)
            self.assertEqual(report['episode_counts'],dict(train=1,validation=1,test=1))
            self.assertEqual({row['optimizer_steps'] for row in report['training']},{2})
            self.assertEqual(len({row['batch_schedule_sha256'] for row in report['training']}),1)
            self.assertTrue((output/'README.md').exists())
            baseline=output/'seed_0/untrained_test.npz'
            baseline_hash=hashlib.sha256(baseline.read_bytes()).hexdigest();baseline_mtime=baseline.stat().st_mtime_ns
            args.resume=True
            with patch.object(trainer,'save_plots'):resumed=run(args)
            self.assertEqual(report['metrics'],resumed['metrics'])
            self.assertEqual(hashlib.sha256(baseline.read_bytes()).hexdigest(),baseline_hash)
            self.assertEqual(baseline.stat().st_mtime_ns,baseline_mtime)
            with (output/'.training.lock').open('a') as lock:
                trainer.fcntl.flock(lock,trainer.fcntl.LOCK_EX|trainer.fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'already holds'):run(args)
                trainer.fcntl.flock(lock,trainer.fcntl.LOCK_UN)
            baseline.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'untrained baseline'):run(args)

    def test_shard_resume_matches_uninterrupted_weights_and_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'dataset';cfg,_=sharded_fixture(dataset)
            config=root/'config.json';config.write_text(json.dumps(cfg))
            args=argparse.Namespace(dataset=str(dataset),output=str(root/'reference'),config=str(config),devices=['cpu'],integration=True,production=False,resume=False)
            with patch.object(trainer,'save_plots'):reference=run(args)
            args.output=str(root/'resumed');save=trainer._atomic_checkpoint;interrupted=[]
            def fail_after_commit(path,state):
                save(path,state)
                if Path(path).name=='last.pt' and state['epoch']==1 and not interrupted:
                    interrupted.append(True);raise RuntimeError('simulated power interruption after epoch commit')
            with patch.object(trainer,'_atomic_checkpoint',fail_after_commit),patch.object(trainer,'save_plots'):
                with self.assertRaisesRegex(RuntimeError,'simulated'):run(args)
            state=torch.load(root/'resumed/seed_0/executed/last.pt',weights_only=True)
            self.assertEqual(state['epoch'],1);self.assertEqual(state['optimizer_steps'],1)
            args.resume=True
            with patch.object(trainer,'save_plots'):resumed=run(args)
            self.assertEqual(reference['metrics'],resumed['metrics'])
            for mode in MODES:
                a=torch.load(root/f'reference/seed_0/{mode}/last.pt',weights_only=True)
                b=torch.load(root/f'resumed/seed_0/{mode}/last.pt',weights_only=True)
                self.assertEqual(trainer._state_hash(a['model']),trainer._state_hash(b['model']))
                self.assertEqual(a['optimizer_steps'],b['optimizer_steps'])
                self.assertEqual(a['history'],b['history'])

    def test_shard_production_minimum_and_explicit_unavailable_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'dataset';cfg,_=sharded_fixture(dataset)
            cfg['purpose']='layout_diversity_production'
            with self.assertRaisesRegex(ValueError,'5,000'):validate_config(cfg)
            cfg['purpose']='layout_diversity_integration';config=root/'config.json';config.write_text(json.dumps(cfg))
            args=argparse.Namespace(dataset=str(dataset),output=str(root/'out'),config=str(config),devices=['cuda:0'],integration=True,production=False,resume=False)
            with patch.object(torch.cuda,'is_available',return_value=False),patch.object(torch.cuda,'device_count',return_value=0):
                with self.assertRaisesRegex(ValueError,'Requested device unavailable'):run(args)

    def test_layout_bootstrap_averages_model_seeds_before_resampling(self):
        metrics=[]
        for mode,offset in (('executed',0),('interval',-2),('pairwise',-3)):
            for seed in (0,1):
                metrics.append(dict(mode=mode,model_seed=seed,per_map={
                    '10':{'mean_oracle_utility_regret':10+seed*10+offset},
                    '20':{'mean_oracle_utility_regret':4+seed*2+offset/2}}))
        result=trainer.paired_layout_regret_intervals(metrics)
        difference=result['comparisons']['interval_minus_executed']
        self.assertEqual(difference['layouts'],2)
        self.assertEqual(difference['mean_regret_difference'],-1.5)
        self.assertEqual(difference['ci95'],[-2.,-1.])
        for row in metrics:
            for values in row['per_map'].values():values['layout_sha256']='same_physical_layout'
        duplicate=trainer.paired_layout_regret_intervals(metrics)['comparisons']['interval_minus_executed']
        self.assertEqual(duplicate['layouts'],1);self.assertIsNone(duplicate['ci95'])
        for row in metrics:del row['per_map']['20']
        self.assertIsNone(trainer.paired_layout_regret_intervals(metrics)['comparisons']['interval_minus_executed']['ci95'])


if __name__=='__main__':unittest.main()
