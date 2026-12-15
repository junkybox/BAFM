"""기존 production episode의 관측 feedback을 shard로 재구성하고 대규모 학습한다.

원본 5,000 training/500 validation episode는 재수집하지 않는다. 전체 trace를
검증하며 사전 지정된 최대 8개 시점만 추출한다. Oracle은 새로운 test source에만
별도 저장한다. 완료 shard와 GIF의 hash가 일치해야 resume할 수 있다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from bafm.counterfactual_dataset import pack_records, replay_episode
from bafm.counterfactual_predictor import FEATURE_VERSION, SCALAR_DIM
from bafm.paths import PROJECT_ROOT, project_path, validate_output


PARTITIONS=('train','validation','test')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def snapshot_indices(steps,limit):
    """미래 reward와 무관하게 trace 전체의 양 끝을 포함한 고정 시점을 선택한다."""
    if type(steps) is not int or steps<0 or type(limit) is not int or limit<1:
        raise ValueError('Nonnegative steps and positive limit required')
    return np.linspace(0,steps-1,min(steps,limit),dtype=int).tolist() if steps else []


def select_jobs(plan,integration=False,limit_per_split=None):
    if plan.get('schema')!='counterfactual_episode_plan_v1':raise ValueError('Unsupported episode plan schema')
    if any(type(plan.get(k)) is not int or plan[k]<1 for k in ('snapshot_limit','feedback_lag','candidates')):
        raise ValueError('Positive integer snapshot limit, lag and candidates required')
    jobs=plan['jobs'];ids=[j['episode_id'] for j in jobs]
    if len(ids)!=len(set(ids)) or any(type(i) is not int or i<0 for i in ids):raise ValueError('Duplicate/invalid episode ID')
    actual={p:sum(j['partition']==p for j in jobs) for p in PARTITIONS}
    if actual!=plan['expected_episodes'] or sum(actual.values())!=len(jobs):raise ValueError('Incomplete episode plan')
    if limit_per_split is not None and (not integration or type(limit_per_split) is not int or limit_per_split<1):
        raise ValueError('A positive episode limit requires --integration')
    if not integration and (actual['train']<5000 or actual['validation']<500 or actual['test']<1):
        raise ValueError('Production requires 5000 training and 500 validation source episodes')
    layouts={p:{j['layout_sha256'] for j in jobs if j['partition']==p} for p in PARTITIONS}
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        if layouts[a]&layouts[b]:raise ValueError('Canonical layouts cross dataset partitions')
    map_ids={}
    for job in jobs:
        if (job['map_directory'] not in ('maps_train','maps_test') or type(job['map_index']) is not int
                or job['map_index']<0 or type(job['map_id']) is not int):raise ValueError('Invalid map identity')
        expected_map_id=job['map_index']+(1000000 if job['map_directory']=='maps_test' else 0)
        if job['map_id']!=expected_map_id:raise ValueError('Map IDs must preserve the explicit folder namespace')
        identity=(job['map_directory'],job['map_index'],job['layout_sha256'],job['file_sha256'])
        if job['map_id'] in map_ids and map_ids[job['map_id']]!=identity:raise ValueError('Namespaced map ID collision')
        map_ids[job['map_id']]=identity
        if job['source_kind'] not in ('saved','new'):raise ValueError('Unsupported source kind')
        if job['source_kind']=='new' and job['partition']!='test':raise ValueError('Only test sources may be generated')
    if limit_per_split is None:return sorted(jobs,key=lambda j:j['episode_id'])
    selected=[]
    for partition in PARTITIONS:
        seen=set()
        for job in sorted(jobs,key=lambda j:j['episode_id']):
            if job['partition']!=partition or job['layout_sha256'] in seen:continue
            selected.append(job);seen.add(job['layout_sha256'])
            if len(seen)==limit_per_split:break
        if len(seen)!=limit_per_split:raise ValueError('Not enough distinct layouts for integration limit')
    return selected


def _verify_files(hashes):
    for path,expected in hashes.items():
        if sha(path)!=expected:raise ValueError(f'Hash mismatch: {path}')


def _attempt(root,label):
    parent=root/'_work';parent.mkdir(exist_ok=True)
    index=0
    while True:
        path=parent/f'{label}_attempt_{index:03d}'
        try:path.mkdir();return path
        except FileExistsError:index+=1


def _saved_source(job):
    _verify_files(job['source_sha256'])
    return {key:Path(job[key]) for key in ('summary_path','config_path','trace_path','gif_path')}


def _new_source(job,run_root):
    """새 test rollout의 raw artifacts를 따로 commit하여 재시작 시 재실행하지 않는다."""
    if sha(project_path(job['config_path']))!=job['config_sha256']:
        raise ValueError('Planned source controller config changed')
    target=run_root/'dataset'/'sources'/f"{job['episode_id']:06d}"
    if target.exists():
        commit=read_json(target/'COMPLETE.json')
        if commit['job_sha256']!=object_hash(job):raise ValueError('Fresh source cache job changed')
        _verify_files({target/name:digest for name,digest in commit['files_sha256'].items()})
        return {key:target/name for key,name in commit['paths'].items()}
    stage=_attempt(run_root,f"source_{job['episode_id']:06d}")
    try:
        from bafm.config import load
        from bafm.runner import episode
        from bafm.visualize import replay_episode as render_episode
        cfg=load(job['config_path']);cfg.update(mode='classical',device='cpu',torch_threads=1,
            max_steps=job['max_steps'],coverage_target=job['coverage_target'])
        summary,trace,_=episode(cfg,job['map_index'],job['seed'],training=False,collect=False)
        summary.update(map_file=Path(job['map_path']).name,episode_id=job['episode_id'],partition='test')
        atomic_json(stage/'config.json',cfg)
        (stage/'episodes.jsonl').write_text(json.dumps(summary,allow_nan=False)+'\n',encoding='utf-8')
        trace_name=f"trace_{job['map_index']}_{job['seed']}.json";atomic_json(stage/trace_name,trace)
        _,gif=render_episode(stage,job['map_index'],job['seed'],stage,stride=8)
        paths=dict(summary_path='episodes.jsonl',config_path='config.json',trace_path=trace_name,gif_path=gif.name)
        commit=dict(job_sha256=object_hash(job),paths=paths,
                    files_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()})
        atomic_json(stage/'COMPLETE.json',commit)
        target.parent.mkdir(parents=True,exist_ok=True);stage.rename(target)
        return {key:target/name for key,name in paths.items()}
    except BaseException as error:
        atomic_json(stage/'FAILED.json',dict(error=repr(error),job=job));raise


def _source_values(job,paths):
    raw=paths['summary_path'].read_bytes()
    if not raw.endswith(b'\n'):raise ValueError('Incomplete source summary JSONL')
    rows=[json.loads(line) for line in raw.splitlines()]
    if len(rows)!=1:raise ValueError('Expected exactly one source episode')
    summary=rows[0];cfg=read_json(paths['config_path']);trace=read_json(paths['trace_path'])
    if (summary['map_index']!=job['map_index'] or summary['seed']!=job['seed']
            or summary['map_file']!=Path(job['map_path']).name
            or summary['training_maps']!=(job['map_directory']=='maps_train')
            or summary['partition']!=job['partition'] or summary['episode_id']!=job['episode_id']):
        raise ValueError('Source episode identity differs from plan')
    if cfg['mode']!='classical' or summary['mode']!='classical':raise ValueError('Frozen classical source controller required')
    names=sorted(p.name for p in project_path(job['map_directory']).iterdir())
    if not 0<=job['map_index']<len(names) or names[job['map_index']]!=summary['map_file']:
        raise ValueError('Original map ordering changed')
    return cfg,summary,trace


def _copy_gif(source,target):
    expected=sha(source);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(target)!=expected:raise ValueError('Existing common GIF differs; preserve and inspect it')
        return expected
    temporary=target.with_name(target.name+f'.{os.getpid()}.tmp')
    try:
        shutil.copyfile(source,temporary)
        if sha(temporary)!=expected:raise ValueError('GIF copy/hash mismatch')
        temporary.rename(target)
    finally:
        if temporary.exists():temporary.unlink()
    return expected


def verify_completed(directory,dataset,run_root,job):
    commit=read_json(directory/'COMPLETE.json')
    if commit['job_sha256']!=object_hash(job):raise ValueError('Episode cache job changed')
    _verify_files({directory/name:digest for name,digest in commit['files_sha256'].items()})
    row=commit['episode'];gif=Path(row['gif']).resolve()
    if not gif.is_relative_to((run_root/'gifs').resolve()) or sha(gif)!=row['gif_sha256']:
        raise ValueError('Episode cache GIF path/hash mismatch')
    if (dataset/row['shard']).resolve()!=directory/'train_data.npz':raise ValueError('Invalid shard path')
    if sha(directory/'train_data.npz')!=row['shard_sha256']:raise ValueError('Shard manifest hash mismatch')
    if row['partition']!='test' and ('oracle' in row or (directory/'oracle_eval.npz').exists()):
        raise ValueError('Training/validation shard must not contain an oracle sidecar')
    if row['partition']=='test' and sha(dataset/row['oracle'])!=row['oracle_sha256']:
        raise ValueError('Oracle sidecar hash mismatch')
    if row['rows']<1:raise ValueError('Cached episode has no learning snapshots')
    return row


def collect_job(payload):
    job,run_string,snapshot_limit,lag,candidates=payload
    torch.set_num_threads(1)
    run_root=Path(run_string);dataset=run_root/'dataset';directory=dataset/'episodes'/f"{job['episode_id']:06d}"
    if sha(project_path(job['map_path']))!=job['file_sha256']:raise ValueError('Source map changed')
    paths=_saved_source(job) if job['source_kind']=='saved' else _new_source(job,run_root)
    if directory.exists():return {**verify_completed(directory,dataset,run_root,job),'cached':True}
    stage=_attempt(run_root,f"episode_{job['episode_id']:06d}")
    try:
        cfg,summary,trace=_source_values(job,paths)
        selected=snapshot_indices(len(trace),snapshot_limit)
        records,oracles,report=replay_episode(cfg,summary,trace,candidates=candidates,lag=lag,
            source_id=job['episode_id'],oracle=job['partition']=='test',snapshot_steps=selected)
        if not records:raise ValueError('Source episode produced no eligible learning snapshots; not counted')
        for record in records:record['map_index']=job['map_id']
        arrays=pack_records(records,candidates)
        arrays['episode_id']=np.full(len(records),job['episode_id'],dtype=np.int64)
        arrays['map_local_index']=np.full(len(records),job['map_index'],dtype=np.int64)
        with (stage/'train_data.npz').open('xb') as stream:np.savez_compressed(stream,**arrays)
        row=dict(episode_id=job['episode_id'],partition=job['partition'],map_id=job['map_id'],
            map_local_index=job['map_index'],map_directory=job['map_directory'],map_path=job['map_path'],
            layout_sha256=job['layout_sha256'],map_file_sha256=job['file_sha256'],seed=job['seed'],
            rows=len(records),shard=f"episodes/{job['episode_id']:06d}/train_data.npz",shard_sha256=sha(stage/'train_data.npz'),
            source_kind=job['source_kind'],source_sha256={str(p):sha(p) for p in paths.values()},
            gain_weight=float(cfg['weights'][0]),steps_verified=report['steps_verified'],
            feedback_valid=report['feedback_valid'],feedback_censored=report['feedback_censored'],
            skipped_snapshots=len(report['skipped']),snapshot_steps=selected,trajectory_sha256=report['trajectory_sha256'])
        if job['partition']=='test':
            oracle=np.zeros_like(arrays['prior_upper'])
            for i,gains in enumerate(oracles):oracle[i,:len(gains)]=gains
            sidecar={k:arrays[k] for k in ('source_id','episode_id','map_index','map_local_index','seed','step','valid')}
            sidecar['oracle_gain']=oracle
            with (stage/'oracle_eval.npz').open('xb') as stream:np.savez_compressed(stream,**sidecar)
            row.update(oracle=f"episodes/{job['episode_id']:06d}/oracle_eval.npz",oracle_sha256=sha(stage/'oracle_eval.npz'))
        gif=run_root/'gifs'/f"{job['partition']}_episode_{job['episode_id']:06d}.gif"
        row.update(gif=str(gif),gif_sha256=_copy_gif(paths['gif_path'],gif))
        if job['source_kind']=='saved':_verify_files(job['source_sha256'])
        if sha(project_path(job['map_path']))!=job['file_sha256']:raise ValueError('Source map changed during replay')
        atomic_json(stage/'summary.json',report)
        atomic_json(stage/'COMPLETE.json',dict(job_sha256=object_hash(job),episode=row,
            files_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()}))
        directory.parent.mkdir(parents=True,exist_ok=True);stage.rename(directory)
        return {**row,'cached':False}
    except BaseException as error:
        atomic_json(stage/'FAILED.json',dict(error=repr(error),job=job));raise


def _code_hashes():
    names=('bafm/counterfactual_large.py','bafm/counterfactual_dataset.py','bafm/counterfactual_predictor.py',
        'bafm/counterfactual_replay.py','bafm/counterfactual.py','bafm/belief.py','bafm/runner.py',
        'bafm/visualize.py','classes/env/env.py','classes/env/sensor.py','classes/utils.py',
        'classes/agent/agent.py','classes/agent/node_manager.py','parameter.py')
    return {str(PROJECT_ROOT/p):sha(PROJECT_ROOT/p) for p in names}


def capture_training_request(run_root,config):
    """Collection 전 학습 조건을 고정하며 기존 request는 다시 쓰지 않는다."""
    path=Path(run_root)/'training_request.json';config=project_path(config).resolve()
    request=dict(schema='counterfactual_training_request_v1',config_path=str(config),
        config_sha256=sha(config),code_sha256={str(PROJECT_ROOT/name):sha(PROJECT_ROOT/name)
            for name in ('bafm/counterfactual_train.py','bafm/counterfactual_data.py')})
    if path.exists():
        if read_json(path)!=request:raise ValueError('Planned training request changed; preserve this experiment')
    else:atomic_json(path,request)
    return request


def verify_training_request(run_root,request):
    if read_json(Path(run_root)/'training_request.json')!=request:
        raise ValueError('Immutable training request changed during collection')
    _verify_files({request['config_path']:request['config_sha256'],**request['code_sha256']})


def run(args):
    plan_path=project_path(args.plan).resolve();plan=read_json(plan_path)
    jobs=select_jobs(plan,args.integration,args.limit_per_split)
    if args.workers<1:raise ValueError('Positive workers required')
    out=project_path(args.output).resolve();validate_output(out)
    if out.exists() and not args.resume:raise FileExistsError(out)
    if not out.exists() and args.resume:raise FileNotFoundError('Cannot resume missing experiment')
    expected={p:sum(j['partition']==p for j in jobs) for p in PARTITIONS}
    recipe=dict(schema='counterfactual_large_recipe_v1',plan_sha256=sha(plan_path),plan_path=str(plan_path),
        episode_ids=[j['episode_id'] for j in jobs],integration=args.integration,
        snapshot_limit=plan['snapshot_limit'],snapshot_selection='uniform_decision_indices_including_endpoints',
        feedback_lag=plan['feedback_lag'],candidates=plan['candidates'],code_sha256=_code_hashes())
    if args.resume:
        if read_json(out/'recipe.json')!=recipe:raise ValueError('Resume plan/code/recipe differs; use a new experiment')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'recipe.json',recipe)
    training_request=None if args.collect_only else capture_training_request(out,args.config)
    dataset=out/'dataset';dataset.mkdir(exist_ok=True)
    started=time.perf_counter();rows=[]
    status=dict(stage='collection',pid=os.getpid(),expected_episodes=expected,completed_episodes={p:0 for p in PARTITIONS},
                records=0,workers=args.workers,collection_source='existing October production traces; only test episodes are new')
    atomic_json(out/'status.json',status)
    try:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            pending=[pool.submit(collect_job,(job,str(out),plan['snapshot_limit'],plan['feedback_lag'],plan['candidates'])) for job in jobs]
            try:
                for future in as_completed(pending):
                    row=future.result();rows.append(row)
                    status['completed_episodes'][row['partition']]+=1;status['records']+=row['rows']
                    status['elapsed_seconds']=time.perf_counter()-started;atomic_json(out/'status.json',status)
                    print(json.dumps({k:row[k] for k in ('episode_id','partition','rows','cached','steps_verified')}),flush=True)
            except BaseException:
                for future in pending:future.cancel()
                raise
        if status['completed_episodes']!=expected:raise ValueError('Incomplete episode collection')
        _verify_files(recipe['code_sha256'])
        if sha(plan_path)!=recipe['plan_sha256']:raise ValueError('Episode plan changed during collection')
        rows=sorted(rows,key=lambda r:r['episode_id']);gain_weights={r['gain_weight'] for r in rows}
        if len(gain_weights)!=1:raise ValueError('Inconsistent source gain weights')
        manifest=dict(schema='counterfactual_shards_v1',complete=True,created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
            feature_version=FEATURE_VERSION,scalar_dimension=SCALAR_DIM,plan_kind='edge',gain_weight=gain_weights.pop(),
            feedback_lag=plan['feedback_lag'],candidates=plan['candidates'],snapshot_limit=plan['snapshot_limit'],
            plan_sha256=recipe['plan_sha256'],plan_path=str(plan_path),integration=args.integration,
            expected_episodes=expected,plan_expected_episodes=plan['expected_episodes'],
            split_layouts={p:sorted({r['layout_sha256'] for r in rows if r['partition']==p}) for p in PARTITIONS},
            records=sum(r['rows'] for r in rows),steps_verified=sum(r['steps_verified'] for r in rows),
            episodes=[{k:v for k,v in r.items() if k!='cached'} for r in rows],code_sha256=recipe['code_sha256'],
            provenance='Original separately collected production source episodes reused; not 5000 newly collected episodes.',
            oracle_policy='No train/validation oracle computed or stored; separate test-only sidecars')
        manifest_path=dataset/'manifest.json'
        if manifest_path.exists():
            old=read_json(manifest_path)
            for key in ('episodes','expected_episodes','code_sha256','plan_sha256'):
                if old[key]!=manifest[key]:raise ValueError('Completed manifest changed on resume')
        else:atomic_json(manifest_path,manifest)
        if args.collect_only:
            status.update(stage='collection_complete',elapsed_seconds=time.perf_counter()-started)
            atomic_json(out/'status.json',status);return manifest
        verify_training_request(out,training_request)
        command=[sys.executable,'-m','bafm.counterfactual_train','--dataset',str(dataset),
            '--config',training_request['config_path'],'--output',str(out/'training'),
            '--integration' if args.integration else '--production','--devices',*args.devices]
        if (out/'training').exists():command.append('--resume')
        atomic_json(out/'training_command.json',command);status['stage']='training';atomic_json(out/'status.json',status)
        with (out/'training.log').open('a',encoding='utf-8') as log:
            subprocess.run(command,cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(stage='complete',elapsed_seconds=time.perf_counter()-started);atomic_json(out/'status.json',status)
        return manifest
    except BaseException as error:
        status.update(stage='failed',error=repr(error),elapsed_seconds=time.perf_counter()-started)
        atomic_json(out/'status.json',status);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=8);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--collect-only',action='store_true');parser.add_argument('--integration',action='store_true')
    parser.add_argument('--limit-per-split',type=int)
    parser.add_argument('--config',default='bafm/configs/predictor/diversity.json')
    parser.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    run(parser.parse_args())


if __name__=='__main__':main()
