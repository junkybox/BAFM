"""Synchronized, belief-only algorithm comparison replays from saved traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
from bafm.paths import project_path


def render_pair(job):
    source, output, pair, policies, stride, fps = job
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from classes.env.env import Env
    from classes.utils import get_cell_position_from_coords
    from parameter import FREE, UNKNOWN
    from bafm.runner import seed_all
    torch.set_num_threads(1)
    index, seed = pair
    panels=[]
    for policy in policies:
        folder=Path(source)/policy
        summary=next(json.loads(s) for s in (folder/'episodes.jsonl').read_text().splitlines()
                     if (json.loads(s)['map_index'],json.loads(s)['seed'])==tuple(pair))
        trace=json.loads((folder/f'trace_{index}_{seed}.json').read_text())
        seed_all(seed); env=Env(index,test=not summary['training_maps'])
        names=sorted(p.name for p in project_path('maps_train' if summary['training_maps'] else 'maps_test').iterdir())
        if summary.get('map_file',names[index%len(names)])!=names[index%len(names)]:raise ValueError('Map ordering changed')
        denominator=np.sum(env.ground_truth==FREE)
        if not np.isclose(np.sum(env.robot_belief==FREE)/denominator,summary['initial_coverage'],atol=1e-10):raise ValueError('Initial coverage mismatch')
        panels.append(dict(policy=policy,env=env,trace=trace,denominator=denominator,path=[env.robot_locations[0].copy()],
                           row=dict(coverage=summary['initial_coverage'],distance=0,time=0),summary=summary))
    if len({(p['summary'].get('map_file'),p['summary']['training_maps']) for p in panels})!=1:raise ValueError('Incompatible episodes')
    fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(fontpath,16) if Path(fontpath).exists() else ImageFont.load_default()
    cols=min(3,len(panels)); rows=(len(panels)+cols-1)//cols
    width,height=380,440; frames=[]; total=max(len(p['trace']) for p in panels)
    for step in range(total+1):
        for p in panels:
            if 0<step<=len(p['trace']):
                row=p['trace'][step-1];env=p['env']
                if not np.allclose(env.robot_locations[0],row['location_before']):raise ValueError('Discontinuous trace')
                target=np.asarray(row['executed_target']);env.step(target,0);p['path'].append(target.copy());p['row']=row
                if not np.isclose(np.sum(env.robot_belief==FREE)/p['denominator'],row['coverage'],atol=1e-10):raise ValueError('Coverage mismatch')
        if step%stride and step!=total:continue
        canvas=Image.new('RGB',(cols*width,rows*height+55),'#e9edf1');draw=ImageDraw.Draw(canvas)
        draw.text((12,8),f'Map {index} | seed {seed} | decision {step}',font=font,fill='black')
        draw.text((12,29),'Aligned by decision, not time. Completed episodes hold their final state.',font=font,fill='black')
        for j,p in enumerate(panels):
            x=(j%cols)*width;y=55+(j//cols)*height;env=p['env'];row=p['row']
            draw.text((x+10,y+5),p['policy'].upper()+(' [success]' if p['summary'].get('success_target', p['summary'].get('success95')) else ' [incomplete]') if step>=len(p['trace']) else p['policy'].upper(),font=font,fill='black')
            raster=np.full((*env.robot_belief.shape,3),[145,154,164],dtype=np.uint8)
            raster[env.robot_belief==FREE]=[246,247,248];raster[(env.robot_belief!=FREE)&(env.robot_belief!=UNKNOWN)]=[37,42,52]
            im=Image.fromarray(raster).resize((360,360),Image.Resampling.NEAREST);idraw=ImageDraw.Draw(im)
            points=get_cell_position_from_coords(np.asarray(p['path']),env.belief_info).reshape(-1,2)
            points=[(float(a)*360/raster.shape[1],float(b)*360/raster.shape[0]) for a,b in points]
            if len(points)>1:idraw.line(points,fill='#008c79',width=2)
            for point,color in [(points[0],'#2764d8'),(points[-1],'#e45033')]:
                a,b=point;idraw.ellipse((a-3,b-3,a+3,b+3),fill=color)
            canvas.paste(im,(x+10,y+30))
            draw.text((x+10,y+395),f"{row['coverage']*100:.3f}% | {row['distance']:.1f} m | left {int(p['denominator']-np.sum(env.robot_belief==FREE))}",font=font,fill='black')
            draw.text((x+10,y+417),f"Modeled time {row['time']:.1f} s | steps {min(step,len(p['trace']))}",font=font,fill='black')
        frames.append(canvas.quantize(colors=128))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    target=output/f'map_{index}_seed_{seed}.gif'
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=round(1000/fps),loop=0)
    return dict(map_index=index,seed=seed,policies=policies,frames=len(frames),verified=True,file=target.name)


def compare_sweep(source, date=None, workers=4, stride=4, fps=5):
    source=project_path(source)
    policies=[p.name for p in source.iterdir() if p.is_dir() and (p/'episodes.jsonl').exists()]
    order=['classical','static','rerank','online','bafm','dare'];policies.sort(key=lambda p:(order.index(p) if p in order else len(order),p))
    if len(policies)<2: return None
    sets=[{(r['map_index'],r['seed']) for r in map(json.loads,(source/p/'episodes.jsonl').read_text().splitlines())} for p in policies]
    if not all(s==sets[0] for s in sets):raise ValueError('Policies must have matching map/seed episodes')
    stamp=source/'experiment.json'
    if date is None:
        if not stamp.exists():raise ValueError('Historical run needs --date YYYY-MM-DD; do not guess from moved file timestamps')
        metadata=json.loads(stamp.read_text())
        date=metadata.get('experiment_date') or metadata['started_at'][:10]
    datetime.strptime(date,'%Y-%m-%d')
    output=project_path('runs/bafm/visualizations')/date/source.name/'comparisons'
    output.mkdir(parents=True,exist_ok=False)
    jobs=[(str(source),str(output/'gifs'),pair,policies,stride,fps) for pair in sorted(sets[0])]
    manifest=dict(source=str(source),experiment_date=date,timezone='Asia/Seoul',alignment='decision index; finished episodes held',completed=[])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(render_pair,jobs):
            manifest['completed'].append(result)
            (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
            print(f"Comparison {len(manifest['completed'])}/{len(jobs)}: {result['file']}",flush=True)
    links=['# Algorithm comparison GIFs','',f'Experiment date: {date} (Asia/Seoul). Source: `{source}`.','',
           'Same map and seed across all algorithms. Frames align by decision count, not elapsed time. Blue: start; red: robot; green: executed route. Finished episodes hold their final state. All replayed coverage values verified.','']
    target=json.loads(stamp.read_text()).get('coverage_target') if stamp.exists() else None
    label=f'{target*100:g}% coverage' if target is not None else 'recorded coverage target'
    if (source/'comparison.png').exists():
        plot=os.path.relpath(source/'comparison.png',output)
        links += [f'## Performance at {label}', '', f'[Open comparison graph]({plot})', '', f'![Performance at {label}]({plot})', '']
    links += [f"- [Map {r['map_index']}, seed {r['seed']}](gifs/{r['file']})" for r in manifest['completed']]
    (output/'README.md').write_text('\n'.join(links)+'\n')
    index = output.parents[2]/'README.md'
    entries = sorted(index.parent.glob('*/*/comparisons/README.md'), reverse=True)
    index.write_text('# Comparison replays by experiment date\n\nSame map and seed; all algorithms together, aligned by decision count.\n\n' +
                     '\n'.join(f'- [{entry.parents[2].name} — {entry.parents[1].name}]({entry.relative_to(index.parent)})' for entry in entries) + '\n')
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sweep',required=True);p.add_argument('--date')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--stride',type=int,default=4);p.add_argument('--fps',type=float,default=5)
    a=p.parse_args()
    if min(a.workers,a.stride,a.fps)<=0:p.error('workers, stride and fps must be positive')
    print(compare_sweep(a.sweep,a.date,a.workers,a.stride,a.fps))


if __name__=='__main__':main()
