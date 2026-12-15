"""Shape-bucketed global batches: each real example contributes exactly once."""
from collections import defaultdict
import torch


def global_batches(data, batch_size, world_size, seed):
    groups=defaultdict(list)
    for i,row in enumerate(data):
        groups[(len(row['features']),len(row['sequence']))].append(i)
    rng=torch.Generator().manual_seed(seed)
    batches=[]; width=batch_size*world_size
    for key in sorted(groups):
        indices=groups[key]
        indices=[indices[i] for i in torch.randperm(len(indices),generator=rng).tolist()]
        for start in range(0,len(indices),width):
            real=indices[start:start+width]
            batches.append((real+[real[0]]*(width-len(real)),len(real)))
    return [batches[i] for i in torch.randperm(len(batches),generator=rng).tolist()]


def local_batch(data, indices, valid_count, rank, batch_size, device):
    start=rank*batch_size
    rows=[data[i] for i in indices[start:start+batch_size]]
    x=torch.stack([r['features'] for r in rows]).to(device)
    sequence=torch.stack([r['sequence'] for r in rows]).to(device)
    weights=(torch.arange(start,start+batch_size,device=device)<valid_count).float()
    return x,sequence,weights
