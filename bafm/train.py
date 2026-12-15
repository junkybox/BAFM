"""Collect belief-only teachers from DARE, then train prefix flow offline."""
import argparse
import json
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
import torch
from bafm.config import load
from bafm.flow import PrefixFlow
from bafm.runner import episode, seed_all


def partition_by_layout(data, map_directory='maps_train', split_path=None):
    """Keep rotated/reflected, border-normalized layouts in one partition."""
    from bafm.audit_maps import read_map, variants, digest
    names=sorted(project_path(map_directory).iterdir())
    ids=sorted({r['map_index'] for r in data})
    hashes={i:min(digest(v) for v in variants(read_map(names[i % len(names)])[2])) for i in ids}
    if split_path:
        manifest=json.loads(project_path(split_path).read_text())
        train_paths={str(project_path(p)) for p in manifest['train']}
        val_paths={str(project_path(p)) for p in manifest['validation']}
        train_ids={i for i in ids if str(names[i % len(names)]) in train_paths}
        val_ids={i for i in ids if str(names[i % len(names)]) in val_paths}
        if train_ids & val_ids or train_ids | val_ids != set(ids):
            raise ValueError('Every collected map must appear in exactly one manifest partition')
    else:
        val_ids={i for i in ids if hashes[i]==hashes[ids[-1]]}
        train_ids=set(ids)-val_ids
    if not train_ids or not val_ids:
        raise ValueError('Need at least two distinct layouts for train/validation splitting')
    if {hashes[i] for i in train_ids} & {hashes[i] for i in val_ids}:
        raise ValueError('Equivalent map layouts cross the train/validation split')
    return ([r for r in data if r['map_index'] in train_ids],
            [r for r in data if r['map_index'] in val_ids], sorted(train_ids),sorted(val_ids))


def main():
    import os
    import time
    from datetime import timedelta
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from bafm.distributed import global_batches, local_batch
    p = argparse.ArgumentParser()
    p.add_argument('--split', help='Map-path train/validation manifest')
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    p.add_argument('--maps', type=int, nargs='+')
    p.add_argument('--steps', type=int, default=32); p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=1, help='Belief snapshots per GPU; same-shaped beliefs are bucketed')
    p.add_argument('--device', default='cpu'); p.add_argument('--dataset')
    p.add_argument('--resume', action='store_true', help='Resume completed epochs from last.pt')
    p.add_argument('--min-train-episodes', type=int, default=0)
    p.add_argument('--min-validation-episodes', type=int, default=0)
    a = p.parse_args(); normalize_args(a); validate_output(a.output)
    if min(a.batch_size,a.epochs,a.steps)<1: p.error('Batch size, epochs and steps must be positive')
    world=int(os.environ.get('WORLD_SIZE','1')); rank=int(os.environ.get('RANK','0'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    device=a.device
    if world>1 and device.startswith('cuda'): device=f'cuda:{local_rank}'
    if device.startswith('cuda'): torch.cuda.set_device(torch.device(device))
    if world>1:
        dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo',timeout=timedelta(minutes=60))
    def barrier():
        if world>1: dist.barrier()
    cfg = load(a.config); cfg['device'] = device
    torch.set_num_threads(cfg['torch_threads'])
    out = Path(a.output)
    if a.resume and not a.dataset: p.error('--resume requires an existing --dataset')
    if rank==0: out.mkdir(parents=True, exist_ok=a.resume)
    barrier()
    maps=a.maps
    if maps is None and a.split:
        maps=json.loads(Path(a.split).read_text()).get('collection_indices')
    if maps is None: maps=[0,1,2,3]
    if len(set(maps))!=len(maps): raise ValueError('Collection map indices must be unique')
    seed_all(cfg['seed'])
    started=time.perf_counter()
    if not a.dataset:
        # Collection is CPU work. Each rank simulates a different subset of maps.
        collected=[]
        collect_cfg={**cfg,'device':'cpu','max_steps':a.steps,'mode':'classical'}
        for index in maps[rank::world]:
            _,_,examples=episode(collect_cfg,index,cfg['seed']+index,training=True,collect=True)
            collected.extend({**example,'map_index':index} for example in examples)
            print(f'Rank {rank}: collected map {index}: {len(examples)} decisions',flush=True)
        torch.save(collected,out/f'collection_rank_{rank}.pt')
        barrier()
        if rank==0:
            data=[]
            for r in range(world): data.extend(torch.load(out/f'collection_rank_{r}.pt',weights_only=True))
            data.sort(key=lambda row:maps.index(row['map_index']))
            torch.save(data,out/'belief_dataset.pt')
        barrier()
        data=torch.load(out/'belief_dataset.pt',weights_only=True)
    else:
        data=torch.load(a.dataset,map_location='cpu',weights_only=True)
        if rank==0 and not (out/'belief_dataset.pt').exists(): torch.save(data,out/'belief_dataset.pt')
    if not data: raise RuntimeError('No training decisions')
    train,val,train_ids,val_ids=partition_by_layout(data,split_path=a.split)
    train_episode_ids={r['episode_id'] for r in train if 'episode_id' in r}
    val_episode_ids={r['episode_id'] for r in val if 'episode_id' in r}
    if len(train_episode_ids)<a.min_train_episodes or len(val_episode_ids)<a.min_validation_episodes:
        raise ValueError('Dataset does not contain the requested number of separately collected episodes')
    if rank==0: print(f'Layout-group split: training {train_ids}, validation {val_ids}; world_size={world}',flush=True)
    seed_all(cfg['seed'])
    raw_model=PrefixFlow(hidden=cfg['hidden'],belief=cfg['belief']).to(device)
    model=DistributedDataParallel(raw_model,device_ids=[local_rank] if device.startswith('cuda') else None,
                                  find_unused_parameters=True) if world>1 else raw_model
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    history=[]; best=float('inf')
    import hashlib
    with open(a.dataset or out/'belief_dataset.pt','rb') as source:
        dataset_hash=hashlib.file_digest(source,'sha256').hexdigest()
    if a.resume:
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True)
        if saved['dataset_sha256']!=dataset_hash or saved['global_batch_capacity']!=a.batch_size*world:
            raise ValueError('Resume dataset/global batch size differs from saved run')
        if {k:v for k,v in saved['config'].items() if k!='device'} != {k:v for k,v in cfg.items() if k!='device'}:
            raise ValueError('Resume configuration differs from saved run')
        raw_model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];best=saved['best_val_loss']

    collection_seconds=time.perf_counter()-started
    for epoch in range(len(history),a.epochs):
        barrier(); epoch_start=time.perf_counter()
        model.train(); totals=torch.zeros(4,dtype=torch.float64,device=device)
        batches=global_batches(train,a.batch_size,world,cfg['seed']+epoch)
        for indices,count in batches:
            x,seq,weights=local_batch(train,indices,count,rank,a.batch_size,device)
            nll=-model(x,seq)/seq.shape[1]
            # DDP averages gradients over ranks: compensate for zero-weight padding.
            loss=(nll*weights).sum()*world/count
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            totals[0]+=(nll.detach()*weights).double().sum(); totals[1]+=weights.sum()
        raw_model.eval()
        # Raw module avoids unequal-validation-count DDP collectives.
        with torch.no_grad():
            for indices,count in global_batches(val,a.batch_size,world,cfg['seed']):
                x,seq,weights=local_batch(val,indices,count,rank,a.batch_size,device)
                nll=-raw_model(x,seq)/seq.shape[1]
                totals[2]+=(nll*weights).double().sum();totals[3]+=weights.sum()
        if world>1: dist.all_reduce(totals)
        record=dict(epoch=epoch,train_loss=float(totals[0]/totals[1]),val_loss=float(totals[2]/totals[3]),
                    epoch_seconds=time.perf_counter()-epoch_start,optimizer_steps=len(batches),
                    train_examples=int(totals[1]),validation_examples=int(totals[3]))
        history.append(record)
        if rank==0:
            print(json.dumps(record),flush=True)
            if record['val_loss']<best:
                best=record['val_loss']
                torch.save(dict(model=raw_model.state_dict(),hidden=cfg['hidden'],belief=cfg['belief']),out/'best.pt')
            payload=dict(config={**cfg,'device':a.device},history=history,train_maps=train_ids,
                         heldout_map=val_ids[-1],heldout_maps=val_ids,
                         split_method='canonical occupancy layout groups (D4 + cropped border)',
                         split_manifest=a.split,teacher='belief-only greedy gain/distance tour',
                         world_size=world,batch_size_per_rank=a.batch_size,global_batch_capacity=a.batch_size*world,
                         collection_seconds=collection_seconds,
                         train_episodes=len(train_episode_ids) if train_episode_ids else None,
                         validation_episodes=len(val_episode_ids) if val_episode_ids else None,
                         requested_epochs=a.epochs,dataset_sha256=dataset_hash)
            checkpoint=out/'last.pt.tmp'
            torch.save(dict(model=raw_model.state_dict(),optimizer=optimizer.state_dict(),history=history,
                            best_val_loss=best,config=cfg,dataset_sha256=dataset_hash,
                            global_batch_capacity=a.batch_size*world),checkpoint)
            checkpoint.replace(out/'last.pt')
            temporary=out/'training.json.tmp';temporary.write_text(json.dumps(payload,indent=2));temporary.replace(out/'training.json')
    barrier()
    if world>1: dist.destroy_process_group()
    if rank==0:
        from bafm.visualize import training_plot,training_sequences
        training_plot(out);training_sequences(out,out/'training_sequences.png')


if __name__ == '__main__':
    main()
