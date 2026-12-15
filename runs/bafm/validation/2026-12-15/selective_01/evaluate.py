"""Config subsets를 같은 output에 추가·재개하는 95% coverage 평가 launcher.

기존 rollout launcher의 episode 실행·checkpoint·저장 함수를 재사용한다.
완료된 episode는 검증 후 건너뛰며 기존 결과를 덮어쓰지 않는다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import fcntl
import importlib.util
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[5]
BASE_PATH=ROOT/'runs/bafm/validation/2026-12-15/counterfactual_rollout_01/evaluate.py'
spec=importlib.util.spec_from_file_location('bafm_previous_rollout_evaluate',BASE_PATH)
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
run,save,digest,FLOW,DARE=base.run,base.save,base.digest,base.FLOW,base.DARE
from bafm.config import load


def write_state(path,data):
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def completed(folder,m,seed):
    """완결된 summary와 trajectory만 재사용한다. 부분 episode는 덮어쓰지 않는다."""
    path=folder/'_completed'/f'{m}_{seed}.json';trace_path=folder/f'trace_{m}_{seed}.json'
    if not path.exists():
        if trace_path.exists():
            raise ValueError(f'Partial episode has a trace without summary: {trace_path}; preserve/reconcile it before resuming')
        return False
    if not trace_path.exists():raise ValueError(f'Completed summary has no trace: {path}')
    row=json.loads(path.read_text(encoding='utf-8'));trace=json.loads(trace_path.read_text(encoding='utf-8'))
    if (row['map_index'],row['seed'])!=(m,seed) or row['steps']!=len(trace):raise ValueError(f'Incomplete episode: {path}')
    distance=0.;previous=None
    for index,item in enumerate(trace):
        if item['step']!=index or (previous is not None and item['location_before']!=previous):raise ValueError('Discontinuous completed trace')
        before=item['location_before'];after=item['executed_target']
        distance+=math.hypot(after[0]-before[0],after[1]-before[1]);previous=after
        if not math.isclose(distance,item['distance'],abs_tol=1e-7,rel_tol=1e-9):raise ValueError('Completed trace distance mismatch')
    if not math.isclose(distance,row['distance'],abs_tol=1e-7,rel_tol=1e-9):raise ValueError('Completed summary distance mismatch')
    coverage=trace[-1]['coverage'] if trace else row['initial_coverage']
    if not math.isclose(coverage,row['coverage'],abs_tol=1e-10,rel_tol=1e-9):raise ValueError('Completed summary coverage mismatch')
    if row.get('coverage_target',.95)!=.95:raise ValueError('Completed episode uses a different coverage target')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs',nargs='+',required=True,help='bafm/configs 아래 JSON basename 목록')
    parser.add_argument('--maps',type=int,nargs='+',required=True);parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers-per-gpu',type=int,default=6)
    parser.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--resume',action='store_true',help='완료 episode 검증·재사용(이 launcher는 기본적으로도 안전하게 재개함)')
    parser.add_argument('--render-to',type=Path,help='완료 후 현재 --configs의 개별·통합 GIF를 생성할 새 comparisons directory')
    args=parser.parse_args()
    if min(args.workers_per_gpu,args.steps)<1:parser.error('workers-per-gpu and steps must be positive')
    for name,values in (('configs',args.configs),('maps',args.maps),('seeds',args.seeds),('devices',args.devices)):
        if len(values)!=len(set(values)):parser.error(f'duplicate {name}')
    if min(args.maps+args.seeds)<0:parser.error('maps and seeds must be nonnegative')
    if any(Path(name).name!=name or name in ('.','..') for name in args.configs):parser.error('Use config basenames, without paths or .json')
    import torch
    for device in args.devices:
        parsed=torch.device(device)
        if parsed.type!='cuda' or parsed.index is None or not torch.cuda.is_available() or not 0<=parsed.index<torch.cuda.device_count():
            raise ValueError(f'CUDA device unavailable: {device}')
    filenames=sorted(path.name for path in (ROOT/'maps_test').iterdir())
    if max(args.maps)>=len(filenames):raise ValueError('Map index would wrap modulo the available test maps')
    hashes={filenames[m]:digest(ROOT/'maps_test'/filenames[m]) for m in args.maps}
    configs={name:dict(load(f'bafm/configs/{name}.json'),max_steps=args.steps,coverage_target=.95,device='multiple') for name in args.configs}
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    protocol=dict(date_kst=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat(),maps=args.maps,seeds=args.seeds,
        coverage_target=.95,max_steps=args.steps,map_sha256=hashes,devices=args.devices,
        device_assignment='devices[(map_position + seed_position) % len(devices)]',
        launcher_sha256=digest(Path(__file__)),base_launcher_sha256=digest(BASE_PATH),
        metrics=['success95','distance95','time95','collision_count','planning_failures'],
        exploratory=True,motivation='동일 protocol에서 selective controller와 baselines의 실제 탐사 비교')
    # Registration lock permits disjoint config subsets to run in separate processes.
    with (out/'.registration.lock').open('a') as registration:
        fcntl.flock(registration,fcntl.LOCK_EX)
        old=out/'protocol.json'
        if old.exists():protocol['date_kst']=json.loads(old.read_text(encoding='utf-8'))['date_kst']
        save(old,protocol)
        experiment=out/'experiment.json'
        meta=json.loads(experiment.read_text(encoding='utf-8')) if experiment.exists() else dict(protocol,
            started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),timezone='Asia/Seoul',configs=[])
        meta['configs']=list(dict.fromkeys(meta['configs']+args.configs));write_state(experiment,meta)
        fcntl.flock(registration,fcntl.LOCK_UN)
    locks=[];jobs=[];pools={};started=time.perf_counter()
    try:
        for name in args.configs:
            folder=out/name;(folder/'_completed').mkdir(parents=True,exist_ok=True)
            handle=(folder/'.evaluation.lock').open('a')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close();raise RuntimeError(f'Another process is evaluating {name}')
            locks.append(handle);cfg=configs[name];ckpt=DARE if cfg['mode']=='dare' else FLOW
            save(folder/'config.json',cfg)
            save(folder/'metadata.json',dict(maps=filenames,map_sha256=hashes,seeds=args.seeds,device='multiple',
                checkpoint_sha256=digest(ckpt),coverage_target=.95,coverage_denominator='all free cells, evaluator only',
                timing_note='동시 GPU workers 측정. 같은 map/seed는 모든 config에서 동일 GPU에 배정한다.'))
            for i,m in enumerate(args.maps):
                for j,seed in enumerate(args.seeds):
                    if completed(folder,m,seed):continue
                    jobs.append((folder,name,m,seed,args.devices[(i+j)%len(args.devices)],ckpt,filenames[m],cfg))
            write_state(folder/'status.json',dict(stage='evaluating',pid=os.getpid(),workers_per_gpu=args.workers_per_gpu))
        print(f'{len(jobs)} pending jobs; {args.devices}; {args.workers_per_gpu} workers/GPU',flush=True)
        if jobs:
            pools={device:ProcessPoolExecutor(max_workers=args.workers_per_gpu,mp_context=get_context('spawn')) for device in args.devices}
            futures=[pools[job[4]].submit(run,job) for job in jobs]
            for number,future in enumerate(as_completed(futures),1):print(number,len(futures),future.result(),flush=True)
        for name in args.configs:
            folder=out/name
            if not all(completed(folder,m,seed) for m in args.maps for seed in args.seeds):raise ValueError('Incomplete evaluation grid')
            rows=[json.loads((folder/'_completed'/f'{m}_{seed}.json').read_text(encoding='utf-8')) for m in args.maps for seed in args.seeds]
            save(folder/'episodes.jsonl',''.join(json.dumps(row)+'\n' for row in rows))
            write_state(folder/'status.json',dict(stage='complete',episodes=len(rows),elapsed_seconds=time.perf_counter()-started))
    finally:
        for pool in pools.values():pool.shutdown(cancel_futures=True)
        for handle in locks:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
    if args.render_to:
        renderer=ROOT/'runs/bafm/exports/2026-12-15/counterfactual_rollout_01/render.py'
        subprocess.run([sys.executable,str(renderer),'--sweep',str(out),'--configs',*args.configs,
            '--maps',*map(str,args.maps),'--seeds',*map(str,args.seeds),'--workers',str(min(4,args.workers_per_gpu*len(args.devices))),
            '--output',str(args.render_to.resolve())],check=True,cwd=ROOT)


if __name__=='__main__':main()
