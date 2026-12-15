"""One evaluation process per device; isolated files and deterministic merge."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from bafm.paths import PROJECT_ROOT, normalize_args


def run_evaluation(args, devices):
    normalize_args(args)
    if not devices: raise ValueError('Provide at least one device')
    pairs=[(m,s) for m in args.maps for s in args.seeds]
    if len(set(pairs))!=len(pairs): raise ValueError('Duplicate map/seed episodes are not allowed')
    if len(set(d for d in devices if d.startswith('cuda')))!=sum(d.startswith('cuda') for d in devices):
        raise ValueError('Use each CUDA device at most once')
    devices=devices[:len(pairs)]
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    workers=output/'_workers';workers.mkdir()
    processes=[];handles=[];folders=[]
    started=time.perf_counter()
    try:
        for rank,device in enumerate(devices):
            folder=workers/f'rank_{rank}';folders.append(folder)
            command=[sys.executable,'-m','bafm.runner','--config',args.config,'--device',device,
                     '--maps',*[str(m) for m in args.maps],'--seeds',*[str(s) for s in args.seeds],
                     '--no-save-visuals','--output',str(folder),'--shard-index',str(rank),'--shard-count',str(len(devices))]
            if getattr(args, 'coverage_target', None) is not None: command+=['--coverage-target', str(args.coverage_target)]
            if args.steps is not None: command+=['--steps',str(args.steps)]
            if args.checkpoint: command+=['--checkpoint',args.checkpoint]
            if args.allow_untrained: command+=['--allow-untrained']
            handle=(workers/f'rank_{rank}.log').open('w');handles.append(handle)
            processes.append(subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=handle,stderr=subprocess.STDOUT))
        while True:
            statuses=[p.poll() for p in processes]
            if any(status is not None and status!=0 for status in statuses):
                raise RuntimeError(f'Evaluation worker failed; inspect {workers}/rank_*.log')
            if all(status is not None for status in statuses): break
            time.sleep(.5)
    finally:
        for process in processes:
            if process.poll() is None: process.terminate()
        for process in processes: process.wait()
        for handle in handles: handle.close()
    rows={};metadata=[]
    for folder in folders:
        metadata.append(json.loads((folder/'metadata.json').read_text()))
        for line in (folder/'episodes.jsonl').read_text().splitlines():
            row=json.loads(line); key=(row['map_index'],row['seed'])
            if key in rows: raise RuntimeError(f'Duplicate episode output {key}')
            rows[key]=row
            name=f'trace_{key[0]}_{key[1]}.json'
            shutil.copy2(folder/name,output/name)
    if set(rows)!=set(pairs): raise RuntimeError('Missing or unexpected episode outputs; worker data retained')
    with (output/'episodes.jsonl').open('w') as f:
        for key in pairs:
            f.write(json.dumps(rows[key])+'\n');print(json.dumps(rows[key]),flush=True)
    shutil.copy2(folders[0]/'config.json',output/'config.json')
    meta={**metadata[0],'device':'multiple','devices':devices,'worker_metadata':metadata,
          'parallel_evaluation':True,'evaluation_wall_seconds':time.perf_counter()-started,
          'timing_note':'One worker per GPU; CPU/shared-host contention can affect per-episode timings.'}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if args.save_visuals:
        from bafm.visualize import save_episode_visuals
        for m,s in pairs: save_episode_visuals(output,m,s,args.gifs_dir)
    print(f'Merged {len(rows)} episodes from {len(devices)} devices into {output}',flush=True)
