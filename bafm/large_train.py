"""Resumable independent rollout collection followed by two-GPU training."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from bafm.config import load
from bafm.paths import PROJECT_ROOT, project_path, validate_output


def atomic_json(path, value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def make_jobs(split, train_episodes, validation_episodes, seed):
    names=sorted(project_path('maps_train').iterdir())
    lookup={str(p.relative_to(PROJECT_ROOT)):i for i,p in enumerate(names)}
    jobs=[]
    for partition,count in [('train',train_episodes),('validation',validation_episodes)]:
        indices=[lookup[p] for p in split[partition]]
        if not indices: raise ValueError('Empty map partition')
        for i in range(count):
            episode_id=len(jobs)
            jobs.append(dict(episode_id=episode_id,partition=partition,
                             map_index=indices[i%len(indices)],seed=seed+episode_id,
                             fallback_map_indices=[indices[(i+j)%len(indices)] for j in range(1,5)]))
    return jobs


def collect_job(args):
    job, config, output, steps = args
    from bafm.runner import episode
    from bafm.visualize import replay_episode
    torch.set_num_threads(1)
    output=Path(output);folder=output/'episodes'/f"{job['episode_id']:06d}"
    folder.mkdir(parents=True,exist_ok=True)
    saved=folder/'samples.pt'
    if saved.exists():
        payload=torch.load(saved,weights_only=True)
        if payload['job']!=job:raise ValueError('Saved rollout does not match planned job')
        gif=output/'gifs'/f"{job['partition']}_episode_{job['episode_id']:06d}.gif"
        if not gif.exists():raise ValueError(f'Missing saved GIF: {gif}')
        return {**job,'decisions':len(payload['examples']),'cached':True}
    cfg={**config,'mode':'classical','device':'cpu','max_steps':steps}
    for attempt,index in enumerate([job['map_index'],*job['fallback_map_indices']]):
        actual_seed=job['seed']+attempt*1000003
        summary,trace,examples=episode(cfg,index,actual_seed,training=True,collect=True)
        if examples: break
    if not examples:raise RuntimeError(f'Rollout {job["episode_id"]} produced no decisions after five attempts; not counted')
    summary['map_file']=sorted(p.name for p in project_path('maps_train').iterdir())[index]
    summary.update(episode_id=job['episode_id'],partition=job['partition'])
    (folder/'episodes.jsonl').write_text(json.dumps(summary)+'\n')
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    (folder/f"trace_{index}_{actual_seed}.json").write_text(json.dumps(trace))
    final,gif=replay_episode(folder,index,actual_seed,folder,stride=8)
    (output/'gifs').mkdir(exist_ok=True)
    gif.replace(output/'gifs'/f"{job['partition']}_episode_{job['episode_id']:06d}.gif")
    examples=[{**r,'episode_id':job['episode_id'],'map_index':index,'seed':actual_seed} for r in examples]
    temp=folder/'samples.tmp';torch.save(dict(job=job,examples=examples),temp);temp.replace(saved)
    return {**job,'decisions':len(examples),'success95':summary['success95'],'actual_map_index':index,'actual_seed':actual_seed,'attempts':attempt+1,'cached':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--split',required=True)
    p.add_argument('--config',default='bafm/configs/static.json')
    p.add_argument('--train-episodes',type=int,default=5000);p.add_argument('--validation-episodes',type=int,default=500)
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--steps',type=int,default=256)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--gpus',type=int,default=2);p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.train_episodes,a.validation_episodes,a.epochs,a.steps,a.workers,a.batch_size,a.gpus)<1:p.error('Counts must be positive')
    output=project_path(a.output);validate_output(output);output.mkdir(parents=True,exist_ok=a.resume)
    split_path=project_path(a.split);split=json.loads(split_path.read_text());cfg=load(a.config)
    jobs=make_jobs(split,a.train_episodes,a.validation_episodes,cfg['seed'])
    # Validate actual layouts before launching thousands of episodes, not just filenames.
    from bafm.train import partition_by_layout
    partition_by_layout([{'map_index':i} for i in sorted({j['map_index'] for j in jobs})],split_path=split_path)
    recipe=dict(config=cfg,split=split,train_episodes=a.train_episodes,validation_episodes=a.validation_episodes,
                steps=a.steps,epochs=a.epochs,batch_size_per_gpu=a.batch_size,gpus=a.gpus,device=a.device)
    if a.resume:
        if json.loads((output/'recipe.json').read_text())!=recipe:raise ValueError('Resume recipe differs; use a new experiment directory')
    else:
        atomic_json(output/'recipe.json',recipe);atomic_json(output/'jobs.json',jobs)
    status=dict(stage='collection',pid=os.getpid(),requested_training_episodes=a.train_episodes,
                requested_validation_episodes=a.validation_episodes,requested_epochs=a.epochs,completed_training_episodes=0,
                completed_validation_episodes=0,decisions=0,collection_workers=a.workers)
    atomic_json(output/'status.json',status)
    started=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            pending=[pool.submit(collect_job,(job,cfg,str(output),a.steps)) for job in jobs]
            for future in as_completed(pending):
                try:
                    result=future.result()
                except BaseException as error:
                    status['stage']='failed';status['error']=repr(error);atomic_json(output/'status.json',status)
                    for pending_future in pending: pending_future.cancel()
                    raise
                key='completed_training_episodes' if result['partition']=='train' else 'completed_validation_episodes'
                status[key]+=1;status['decisions']+=result['decisions'];status['collection_seconds']=time.perf_counter()-started
                atomic_json(output/'status.json',status)
                print(json.dumps(result),flush=True)
        status['stage']='merging_dataset';atomic_json(output/'status.json',status)
        dataset=output/'belief_dataset.pt'
        if not dataset.exists():
            data=[]
            for job in jobs:
                data.extend(torch.load(output/'episodes'/f"{job['episode_id']:06d}"/'samples.pt',weights_only=True)['examples'])
            temp=output/'belief_dataset.tmp';torch.save(data,temp);temp.replace(dataset);del data
        status['stage']='training';atomic_json(output/'status.json',status)
        train_output=output/'training'
        cmd=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={a.gpus}',
             '-m','bafm.train','--config',str(project_path(a.config)),'--split',str(split_path),
             '--dataset',str(dataset),'--epochs',str(a.epochs),'--batch-size',str(a.batch_size),'--device',a.device,
             '--min-train-episodes',str(a.train_episodes),'--min-validation-episodes',str(a.validation_episodes),'--output',str(train_output)]
        if (train_output/'last.pt').exists():cmd+=['--resume']
        elif train_output.exists():raise RuntimeError('Training folder exists without last.pt; preserve it and resolve the interrupted first epoch before resuming')
        atomic_json(output/'training_command.json',cmd)
        with (output/'training.log').open('a') as log:
            subprocess.run(cmd,cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status['stage']='complete';status['elapsed_seconds']=time.perf_counter()-started
        atomic_json(output/'status.json',status)
    except BaseException as error:
        status['stage']='failed';status['error']=repr(error);atomic_json(output/'status.json',status)
        raise


if __name__=='__main__':main()
