"""2026-12-15 같은 map·seed에서 95% coverage까지의 실제 탐사 성능을 비교한다."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
from bafm.config import load

NAMES = 'static rerank bafm cf_upper cf_executed cf_interval cf_pairwise dare'.split()
EDGE_NAMES = 'rerank cf_upper cf_executed cf_interval cf_pairwise'.split()
MAPS = [19,39,58,74,88,95]
SEEDS = [7,11]
FLOW = Path('runs/bafm/training/2026-10-22/large_5000_200_01/training/best.pt')
DARE = Path('/home3/mjk/DARE/runs/2026.05.08/08.30.44_train_diffusion_transformer_node_exploration_node/checkpoints/epoch=0160-val_loss=0.058.ckpt')
OUTPUT = Path('runs/bafm/evaluation/2026-12-15/counterfactual_rollout_01')
PLAN = Path('runs/bafm/validation/2026-12-14/counterfactual_diversity_01/plan.json')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, data):
    text = data if isinstance(data,str) else json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f'Conflicting result {path}')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.rename(path)

def run(job):
    folder, name, m, seed, device, checkpoint, filename, cfg = job
    import torch
    from bafm.runner import episode
    torch.cuda.set_device(device)
    start = time.perf_counter()
    summary, trace, _ = episode(dict(cfg, device=device), m, seed, checkpoint)
    summary.update(device=device, map_file=filename, wall_seconds=time.perf_counter()-start)
    save(folder / f'trace_{m}_{seed}.json', trace)
    save(folder / '_completed' / f'{m}_{seed}.json', summary)
    return name, m, seed, summary['steps'], round(summary['wall_seconds'],1)

def main():
    import numpy as np
    p=argparse.ArgumentParser()
    p.add_argument('--edge',action='store_true',help='기존 25% uniform edge mixture로 후보 다양성 진단')
    p.add_argument('--configs', nargs='+',choices=NAMES)
    p.add_argument('--workers-per-gpu',type=int,default=4)
    p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    names=EDGE_NAMES if args.edge else NAMES
    args.configs=args.configs or names
    if not set(args.configs)<=set(names): raise ValueError('Unplanned config')
    if len(set(args.configs)) != len(args.configs): raise ValueError('duplicate configs')
    plan=json.loads(PLAN.read_text())
    pool=sorted(set(plan['eligible_test_indices'])-set(plan['selected_test_indices']))
    assert sorted(np.random.default_rng(20261215).choice(pool,6,replace=False))==MAPS
    filenames=sorted(p.name for p in Path('maps_test').iterdir())
    hashes={filenames[m]:digest(Path('maps_test')/filenames[m]) for m in MAPS}
    out=args.output or (OUTPUT.with_name('counterfactual_edge_01') if args.edge else OUTPUT)
    out.mkdir(exist_ok=True,parents=True)
    protocol=dict(date_kst='2026-12-15',configs=names,maps=MAPS,seeds=SEEDS,
        candidates=16,horizon_flow=4,coverage_target=.95,max_steps=512,
        plan_sha256=digest(PLAN),selection_seed=20261215,eligible_count=len(pool),
        primary='cf_pairwise',metrics=['success95','distance95','time95','collision_count','planning_failures'],
        map_sha256=hashes, references=[n for n in names if n!='cf_pairwise'])
    if args.edge:
        protocol.update(edge_proposal=True, edge_mixture=.25,exploratory=True,
                        motivation='동일 지도 재사용. 1차 평가에서 관측한 첫 이동 중복의 영향 진단')
    save(out/'protocol.json',protocol)
    if not (out/'experiment.json').exists():
        save(out/'experiment.json',dict(protocol,started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),timezone='Asia/Seoul'))
    jobs = []
    for name in args.configs:
        folder=out/name
        (folder/'_completed').mkdir(parents=True,exist_ok=True)
        ckpt = DARE if name=='dare' else FLOW
        cfg=dict(load(f'bafm/configs/{name}.json'),max_steps=512,coverage_target=.95,device='multiple')
        if args.edge: cfg.update(edge_proposal=True,edge_mixture=.25)
        assert cfg['mode']==name and cfg['candidates']==16
        save(folder/'config.json',cfg)
        cfg=load(folder/'config.json')
        save(folder/'metadata.json',dict(maps=filenames,map_sha256=hashes,seeds=SEEDS,device='multiple',
            checkpoint_sha256=digest(ckpt), coverage_target=.95, coverage_denominator='all free cells, evaluator only',
            timing_note='동시 worker 실행 중 측정. 각 episode의 실제 device는 episodes.jsonl에 기록한다.'))
        for i,m in enumerate(MAPS):
            for j,seed in enumerate(SEEDS):
                device=args.devices[(i+j)%len(args.devices)]
                if (folder/'_completed'/f'{m}_{seed}.json').exists():
                    assert (folder/f'trace_{m}_{seed}.json').exists()
                    continue
                jobs.append((folder,name,m,seed,device,ckpt,filenames[m],cfg))
    print(f'{len(jobs)} jobs, {args.devices}, {args.workers_per_gpu} workers per device',flush=True)
    if jobs:
        pools={d: ProcessPoolExecutor(max_workers=args.workers_per_gpu,mp_context=get_context('spawn')) for d in args.devices}
        try:
            tasks=[pools[j[4]].submit(run,j) for j in jobs]
            for k,f in enumerate(as_completed(tasks),1):
                print(k,len(tasks),f.result(),flush=True)
        finally:
            for pool in pools.values(): pool.shutdown()
    for name in args.configs:
        folder=out/name
        rows=[json.loads((folder/'_completed'/f'{m}_{s}.json').read_text()) for m in MAPS for s in SEEDS]
        save(folder/'episodes.jsonl',''.join(json.dumps(r)+'\n' for r in rows))

if __name__=='__main__':
    main()
