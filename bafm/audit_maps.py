"""Non-destructive map identity and heuristic layout-overlap audit."""
import argparse
import hashlib
import json
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
from collections import defaultdict
import numpy as np
from skimage import io
from skimage.measure import block_reduce
from skimage.transform import resize


def digest(array):
    return hashlib.sha256(str(array.shape).encode()+array.tobytes()).hexdigest()


def variants(array):
    for k in range(4):
        a=np.rot90(array,k)
        yield a
        yield np.fliplr(a)


def read_map(path):
    raw=io.imread(project_path(path),as_gray=True).astype(int)
    reduced=block_reduce(raw,2,np.min)
    free=(reduced>150)|((reduced<=80)&(reduced>=50))
    yy,xx=np.where(free)
    cropped=free[yy.min():yy.max()+1,xx.min():xx.max()+1] if len(xx) else free
    return raw,free,cropped


def thumbnail(array,size):
    return resize(array.astype(float),(size,size),order=0,preserve_range=True,anti_aliasing=False)>.5


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--threshold',type=float,default=.90)
    a=p.parse_args(); normalize_args(a); validate_output(a.output);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    records=[];small=[];crops=[]
    for folder in ('maps_train','maps_test'):
        for index,path in enumerate(sorted(project_path(folder).iterdir())):
            raw,free,crop=read_map(path)
            row=dict(path=str(path.relative_to(PROJECT_ROOT)),folder=folder,index=index,file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     pixel_sha256=digest(raw),occupancy_sha256=digest(free),
                     layout_sha256=min(digest(v) for v in variants(crop)),shape=list(free.shape),free_cells=int(free.sum()))
            records.append(row);crops.append(crop);small.append(thumbnail(crop,32).reshape(-1))
            if len(records)%500==0:print('Read',len(records),flush=True)
    train=[i for i,r in enumerate(records) if r['folder']=='maps_train']
    test=[i for i,r in enumerate(records) if r['folder']=='maps_test']
    groups={}
    for key in ('file_sha256','pixel_sha256','occupancy_sha256','layout_sha256'):
        g=defaultdict(list)
        for i,r in enumerate(records):g[r[key]].append(i)
        groups[key]=[[records[i]['path'] for i in ids] for ids in g.values() if len(ids)>1]
    matrix=np.asarray([small[i] for i in train],dtype=np.float32)
    sizes=matrix.sum(1)
    near=[]
    for counter,i in enumerate(test):
        # Rotation/reflection and bounding-box normalization reduce dependence on border/start marker.
        qs=np.array([thumbnail(v,32).reshape(-1) for v in variants(crops[i])],dtype=np.float32)
        inter=qs@matrix.T; scores=inter/np.maximum(qs.sum(1)[:,None]+sizes[None,:]-inter,1)
        shortlist=np.argsort(scores.max(0))[-12:]
        candidates=[];q128=[thumbnail(v,128) for v in variants(crops[i])]
        # Always audit the eight used training/validation maps too.
        shortlist=sorted(set(shortlist.tolist()+list(range(min(8,len(train))))))
        for local in shortlist:
            j=train[local];b=thumbnail(crops[j],128)
            overlaps=[np.logical_and(q,b).sum()/max(np.logical_or(q,b).sum(),1) for q in q128]
            candidates.append(dict(train_path=records[j]['path'],train_index=records[j]['index'],
                                   normalized_free_iou=float(max(overlaps)),transform=int(np.argmax(overlaps))))
        candidates.sort(key=lambda r:-r['normalized_free_iou'])
        near.append(dict(test_path=records[i]['path'],test_index=records[i]['index'],nearest=candidates[:5],
                         nearest_used=min(candidates,key=lambda r:-r['normalized_free_iou'] if r['train_index']<8 else float('inf')),
                         flagged=any(c['normalized_free_iou']>=a.threshold for c in candidates)))
        if (counter+1)%20==0:print('Compared test maps',counter+1,flush=True)
    train_hashes={records[i]['layout_sha256'] for i in train}
    blocked={r['test_index'] for r in near if r['flagged']}
    exact_test={records[i]['index'] for i in test if records[i]['layout_sha256'] in train_hashes}
    # Previously inspected evaluation maps are development data, never final holdout.
    development=set(range(5))
    eligible=[records[i] for i in test if records[i]['index'] not in development|blocked|exact_test]
    rng=np.random.default_rng(20261020)
    # Exact-equivalence groups never cross train/validation boundaries.
    g=defaultdict(list)
    for i in train:g[records[i]['layout_sha256']].append(records[i])
    ids=sorted(g);rng.shuffle(ids)
    val_ids=set(ids[:max(1,len(ids)//10)])
    split=dict(seed=20261020,near_threshold=a.threshold,
               train=[r['path'] for h in ids if h not in val_ids for r in g[h]],
               validation=[r['path'] for h in ids if h in val_ids for r in g[h]],
               final_test_candidates=[r['path'] for r in eligible],
               final_test_indices=[r['index'] for r in eligible],
               already_inspected_test=[records[i]['path'] for i in test if records[i]['index'] in development],
               quarantined_test=[records[i]['path'] for i in test if records[i]['index'] in blocked|exact_test],
               status='PROPOSED: near-match visual review and dataset provenance checks required; no maps moved. Existing checkpoint has its own historical split.')
    (out/'inventory.json').write_text(json.dumps(records,indent=2))
    (out/'duplicates.json').write_text(json.dumps(groups,indent=2))
    (out/'near_matches.json').write_text(json.dumps(near,indent=2))
    (out/'proposed_split.json').write_text(json.dumps(split,indent=2))
    # Save the actual historical split by filename, not merely an ambiguous integer.
    names=[records[i]['path'] for i in train]
    historical=dict(train=names[:7],validation=names[7:8],evaluated_test=[records[i]['path'] for i in test if records[i]['index']<5])
    (out/'historical_split.json').write_text(json.dumps(historical,indent=2))
    cross={k:[g for g in v if any(s.startswith('maps_train/') for s in g) and any(s.startswith('maps_test/') for s in g)] for k,v in groups.items()}
    summary=dict(train_maps=len(train),test_maps=len(test),cross_folder_duplicate_groups={k:len(v) for k,v in cross.items()},
                 flagged_near_test=len(blocked),exact_layout_overlapping_test=len(exact_test),final_test_candidates=len(eligible),
                 used_test_nearest=[r for r in near if r['test_index']<5])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=sorted(near,key=lambda r:-r['nearest'][0]['normalized_free_iou'])[:5]
    selected += [r for r in near if r['test_index']<5 and r not in selected]
    lookup={r['path']:i for i,r in enumerate(records)}
    fig,axes=plt.subplots(len(selected),2,figsize=(8,len(selected)*3),squeeze=False,layout='constrained')
    for axesrow,row in zip(axes,selected):
        match=row['nearest'][0]
        for ax,path in zip(axesrow,[row['test_path'],match['train_path']]):
            ax.imshow(crops[lookup[path]],cmap='gray');ax.set_title(path);ax.axis('off')
        axesrow[1].set_title(match['train_path']+f"\nnormalized IoU={match['normalized_free_iou']:.3f}")
    fig.savefig(out/'layout_review.png',dpi=130);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='used_test_nearest'},indent=2),flush=True)


if __name__=='__main__':main()
