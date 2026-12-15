"""Offline plots and verified sensor replay of saved DARE exploration traces.

Run from the repository root. Replay never resamples or reruns the learned policy.
"""
import argparse
import json
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from bafm.coverage import metric_keys

COLORS = {'classical':'#718096', 'static':'#2764d8', 'rerank':'#e49622',
          'online':'#9360b8', 'bafm':'#008c79', 'dare':'#d64f57'}


def training_plot(directory, output=None):
    directory = project_path(directory)
    output = project_path(output) if output else directory/'training_loss.png'
    data = json.loads((directory/'training.json').read_text())
    history = data['history']
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], label='Training', color='#2764d8')
    valid = [r for r in history if r['val_loss'] is not None]
    if valid:
        ax.plot([r['epoch'] for r in valid], [r['val_loss'] for r in valid], label=f"Held-out maps {data.get('heldout_maps', [data['heldout_map']])}", color='#008c79')
        best = min(valid, key=lambda r:r['val_loss'])
        ax.scatter(best['epoch'], best['val_loss'], color='#cf4f45', zorder=4)
        ax.annotate(f"Best: epoch {best['epoch']}\nloss {best['val_loss']:.3f}",
                    (best['epoch'], best['val_loss']), xytext=(-90, 40), textcoords='offset points',
                    arrowprops={'arrowstyle':'->', 'color':'#555'})
    ax.set(title='B-AFM base-policy training', xlabel='Epoch (zero-based)', ylabel='Per-token negative log likelihood')
    ax.grid(alpha=.2); ax.legend(); fig.savefig(output, dpi=160); plt.close(fig)
    return output


def training_sequences(directory, output):
    import torch
    from bafm.flow import PrefixFlow
    directory = project_path(directory)
    rows = torch.load(directory/'belief_dataset.pt', map_location='cpu', weights_only=True)
    state = torch.load(directory/'best.pt', map_location='cpu', weights_only=True)
    model = PrefixFlow(hidden=state['hidden'], belief=state['belief']).eval()
    model.load_state_dict(state['model'])
    metadata = json.loads((directory/'training.json').read_text())
    generator = torch.Generator().manual_seed(0)
    indices = np.linspace(0, len(rows)-1, min(6, len(rows)), dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    for ax, index in zip(axes.flat, indices):
        row = rows[index]; xy = row['features'][:, :2].numpy()*100
        teacher = row['sequence'].numpy()
        sampled = model.sample(row['features'], 1, len(teacher), generator=generator)[0].numpy()
        ax.scatter(xy[:,0], xy[:,1], color='#aeb8c2', s=18, label='Frontier viewpoints')
        for sequence, color, name, style in [(teacher,'#008c79','Teacher','-'), (sampled,'#d95742','Model sample','--')]:
            points=np.vstack(([0.,0.],xy[sequence]))
            ax.plot(points[:,0],points[:,1],style,color=color,marker='o',markersize=3,label=name)
        ax.scatter(0,0,marker='*',s=140,color='#2764d8',label='Robot')
        split='held out' if row['map_index'] in metadata.get('heldout_maps', [metadata['heldout_map']]) else 'train'
        ax.set(title=f"Snapshot {index} · map {row['map_index']} ({split})",xlabel='Relative x (m)',ylabel='Relative y (m)')
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(indices):]: ax.axis('off')
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Recorded training snapshots: teacher vs best-checkpoint sample\nConnecting lines indicate target order, NOT collision-free routes', fontsize=12)
    fig.savefig(output,dpi=160); plt.close(fig)


def sweep_plot(directory, output=None):
    directory=project_path(directory)
    output=project_path(output) if output else directory/'comparison.png'
    groups={p.name:[json.loads(line) for line in (p/'episodes.jsonl').read_text().splitlines()]
            for p in sorted(directory.iterdir()) if p.is_dir() and (p/'episodes.jsonl').exists()}
    if not groups: raise ValueError('No episode result files found')
    target, success_key, distance_key, time_key = metric_keys([r for rows in groups.values() for r in rows])
    order=[m for m in COLORS if m in groups]+[m for m in groups if m not in COLORS]
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for ax,key,title,unit in zip(axes.flat,[distance_key,time_key,'redundant_distance','adaptation_seconds'],
                               [f'Distance to {target*100:g}% coverage (successful episodes)',f'Modeled time to {target*100:g}% (successful episodes)',
                                'Repeated-edge travel (all episodes)','Reward fitting + adaptation overhead'],['m','s','m','s']):
        for i,mode in enumerate(order):
            rows=groups[mode]; vals=[r[key] for r in rows if r[key] is not None]
            if not vals: continue
            mean=float(np.mean(vals)); color=COLORS.get(mode,'#555')
            ax.bar(i,mean,color=color,alpha=.7)
            maps=sorted({r['map_index'] for r in rows})
            for j,m in enumerate(maps):
                mv=[r[key] for r in rows if r['map_index']==m and r[key] is not None]
                if mv: ax.scatter(i+(j-(len(maps)-1)/2)*.045,np.mean(mv),s=22,color='#222',zorder=3)
            ax.text(i,mean,f'{mean:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set_xticks(range(len(order)),order,rotation=15); ax.set(title=title,ylabel=unit)
        ax.grid(axis='y',alpha=.2); ax.margins(y=.15)
    success=', '.join(f"{m}: {sum(r[success_key] for r in groups[m])}/{len(groups[m])}" for m in order)
    fig.suptitle(f'Exploration evaluation · bars: episode means; dots: map means\n{target*100:g}% coverage success — '+success,fontsize=11)
    fig.savefig(output,dpi=160); plt.close(fig)
    return output


def coverage_plot(directory, map_index, seed, output):
    directory=project_path(directory); fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    summaries_for_target=[]
    for mode,color in COLORS.items():
        path=directory/mode/f'trace_{map_index}_{seed}.json'
        if not path.exists(): continue
        rows=json.loads(path.read_text())
        summaries=[json.loads(l) for l in (directory/mode/'episodes.jsonl').read_text().splitlines()]
        summary=next(r for r in summaries if r['map_index']==map_index and r['seed']==seed)
        summaries_for_target.append(summary)
        coverage=[summary['initial_coverage']*100]+[r['coverage']*100 for r in rows]
        for ax,key in zip(axes,['distance','time']):
            ax.plot([0]+[r[key] for r in rows],coverage,label=mode,color=color)
    target, *_ = metric_keys(summaries_for_target)
    for ax,label in zip(axes,['Travel distance (m)','Modeled traversal + compute time (s)']):
        ax.axhline(target*100,color='#777',linestyle=':',linewidth=1)
        ax.set(xlabel=label,ylabel='Observed free-space coverage (%)',ylim=(0,102)); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle(f'Test map index {map_index}, seed {seed} · recorded trajectories')
    fig.savefig(output,dpi=160); plt.close(fig)


def replay_episode(directory, map_index, seed, output, stride=4, fps=5):
    import imageio.v2 as imageio
    from classes.env.env import Env
    from classes.utils import get_cell_position_from_coords, get_frontier_in_map
    from bafm.runner import seed_all
    from parameter import FREE, UNKNOWN
    if stride<1 or fps<=0: raise ValueError('stride and fps must be positive')
    directory=project_path(directory); output=project_path(output); output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((directory/f'trace_{map_index}_{seed}.json').read_text())
    summaries=[json.loads(l) for l in (directory/'episodes.jsonl').read_text().splitlines()]
    summary=next(r for r in summaries if r['map_index']==map_index and r['seed']==seed)
    if any('executed_target' not in r for r in rows):
        raise ValueError('This older trace lacks executed waypoints; exact replay is unavailable')
    seed_all(seed); env=Env(map_index,test=not summary['training_maps'])
    if summary.get('map_file'):
        names=sorted(p.name for p in project_path('maps_train' if summary['training_maps'] else 'maps_test').iterdir())
        if names[map_index%len(names)]!=summary['map_file']: raise ValueError('Map file ordering differs from original run')
    denominator=np.sum(env.ground_truth==FREE)
    if not np.isclose(np.sum(env.robot_belief==FREE)/denominator,summary['initial_coverage'],atol=1e-10):
        raise ValueError('Initial belief differs from recorded run')
    trajectory=[env.robot_locations[0].copy()]
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    cmap=ListedColormap(['#252a34','#939ca8','#f6f7f8'])
    final=output/f'map_{map_index}_seed_{seed}_final.png'
    gif=output/f'map_{map_index}_seed_{seed}.gif'
    def draw(row):
        for ax in axes: ax.clear()
        belief=np.where(env.robot_belief==FREE,2,np.where(env.robot_belief==UNKNOWN,1,0))
        cells=get_cell_position_from_coords(np.asarray(trajectory),env.belief_info).reshape(-1,2)
        for ax in axes:
            ax.imshow(belief,cmap=cmap,vmin=0,vmax=2,interpolation='nearest')
            ax.scatter(cells[0,0],cells[0,1],s=40,color='#2764d8',label='Start',zorder=5)
            ax.scatter(cells[-1,0],cells[-1,1],s=65,marker='*',color='#e45033',label='Robot',zorder=6)
            ax.set_xticks([]); ax.set_yticks([])
        frontiers=get_frontier_in_map(env.belief_info)
        if frontiers:
            points=get_cell_position_from_coords(np.array(list(frontiers)),env.belief_info).reshape(-1,2)
            axes[0].scatter(points[:,0],points[:,1],s=4,color='#d04d48',label='Current frontiers')
        axes[0].set_title('Partial occupancy map + frontiers')
        axes[1].plot(cells[:,0],cells[:,1],color='#008c79',linewidth=1.8,label='Executed path')
        plan=row.get('selected_frontier_sequence')
        if plan:
            points=get_cell_position_from_coords(np.array(plan),env.belief_info).reshape(-1,2)
            axes[1].scatter(points[:,0],points[:,1],facecolors='none',edgecolors='#9862cd',s=40,label='Pre-action plan targets')
            for j,p in enumerate(points): axes[1].text(p[0]+2,p[1],str(j+1),color='#7744aa',fontsize=8)
        axes[1].set_title('Executed trajectory + last planned targets')
        for ax in axes: ax.legend(loc='lower right',fontsize=7)
        fig.suptitle(f"{summary['mode'].upper()} · map {summary.get('map_file', map_index)} · seed {seed} · step {row['step']+1}\n"
                     f"Coverage {row['coverage']*100:.3f}% (remaining cells: {row.get('remaining_free_cells', summary.get('total_free_cells', int(denominator))-int(np.sum(env.robot_belief==FREE)))})   |   travel {row['distance']:.1f} m   |   recorded time {row['time']:.1f} s",fontsize=12)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
    with imageio.get_writer(gif,mode='I',duration=1000/fps,loop=0) as writer:
        initial=dict(step=-1,coverage=summary['initial_coverage'],distance=0.,time=0.)
        writer.append_data(draw(initial))
        for i,row in enumerate(rows):
            if not np.allclose(env.robot_locations[0],row['location_before']): raise ValueError('Discontinuous saved trajectory')
            target=np.array(row['executed_target']); env.step(target,0); trajectory.append(target.copy())
            coverage=np.sum(env.robot_belief==FREE)/denominator
            if not np.isclose(coverage,row['coverage'],atol=1e-10):
                raise ValueError(f"Replay coverage mismatch at step {i}: {coverage} vs {row['coverage']}")
            if (i+1)%stride==0 or i==len(rows)-1: writer.append_data(draw(row))
        if not rows: draw(initial)
        fig.savefig(final,dpi=160)
    plt.close(fig)
    (output/f'map_{map_index}_seed_{seed}_replay.json').write_text(json.dumps(dict(
        source=str(directory),steps_verified=len(rows),coverage_matches=True,
        note='Sensor replay of recorded waypoints; no policy inference. GIF time is display time, not robot time.'),indent=2))
    return final,gif


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training'); p.add_argument('--sweep'); p.add_argument('--run')
    p.add_argument('--mode',default='bafm'); p.add_argument('--map',type=int,default=0)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--stride',type=int,default=4)
    p.add_argument('--fps',type=float,default=5); p.add_argument('--output',required=True)
    a=p.parse_args(); normalize_args(a); validate_output(a.output)
    if not any([a.training,a.sweep,a.run]): p.error('Provide --training, --sweep or --run')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    if a.training:
        training_plot(a.training,out/'training_loss.png')
        training_sequences(a.training,out/'training_sequences.png')
    if a.sweep:
        sweep_plot(a.sweep,out/'comparison.png')
        coverage_plot(a.sweep,a.map,a.seed,out/'coverage.png')
    run=a.run or (str(Path(a.sweep)/a.mode) if a.sweep else None)
    if run: replay_episode(run,a.map,a.seed,out,a.stride,a.fps)
    print(f'Visualizations saved to {out.resolve()}')


if __name__=='__main__': main()


def save_episode_visuals(run, map_index, seed, gifs_dir=None):
    """Render verified replay, keeping all episode GIFs in a shared directory."""
    run = project_path(run)
    final, gif = replay_episode(run, map_index, seed, run/'visuals')
    destination = project_path(gifs_dir) if gifs_dir else run/'gifs'
    destination.mkdir(parents=True, exist_ok=True)
    mode = run.name if gifs_dir else json.loads((run/'config.json').read_text())['mode']
    target = destination/f'{mode}_map_{map_index}_seed_{seed}.gif'
    gif.replace(target)
    return final, target


def save_counterfactual_visuals(example_dir, gifs_dir, label, map_index, seed):
    """저장된 partial-map evidence와 fixed-plan bounds를 GIF로 그린다.

    Oracle gain을 표시하지 않으며 원래 trajectory의 replay 진단이다.
    실제 저장된 lag마다 frame을 만들며 lag 0은 반드시 포함되어야 한다.
    두 출력 중 하나라도 존재하면 덮어쓰지 않고 중단한다.
    """
    import io
    import re
    import imageio.v2 as imageio
    from matplotlib import font_manager
    from bafm.counterfactual import utility_preferences

    example_dir, gifs_dir = Path(example_dir), Path(gifs_dir)
    if not isinstance(label,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',label):
        raise ValueError('label must contain only letters, digits, underscore or hyphen')
    gif = gifs_dir/f'{label}_map_{int(map_index)}_seed_{int(seed)}_bounds.gif'
    final = example_dir/'bounds_final.png'
    for destination in (gif,final):
        if destination.exists(): raise FileExistsError(f'기존 결과 보존: {destination}')
    metadata = json.loads((example_dir/'example.json').read_text(encoding='utf-8'))
    snapshot_step = metadata.get('snapshot_step')
    if (isinstance(snapshot_step,bool) or not isinstance(snapshot_step,int)
            or snapshot_step < 0):
        raise ValueError('snapshot_step must be a nonnegative integer')
    with np.load(example_dir/'example.npz',allow_pickle=False) as stored:
        map_keys = [key for key in stored.files if key.startswith('observed_map_lag_')]
        if any(not re.fullmatch(r'observed_map_lag_(0|[1-9][0-9]*)',key) for key in map_keys):
            raise ValueError('invalid observed-map lag key')
        lags = sorted(int(key.rsplit('_',1)[1]) for key in map_keys)
        if not lags or lags[0] != 0:
            raise ValueError('stored observations must include lag 0')
        expected_bounds = {f'bounds_lag_{lag}' for lag in lags}
        actual_bounds = {key for key in stored.files if key.startswith('bounds_lag_')}
        if expected_bounds != actual_bounds:
            raise ValueError('observed-map and bounds lag keys differ')
        historical = stored['historical_map'].copy()
        maps = [stored[f'observed_map_lag_{lag}'].copy() for lag in lags]
        bounds = [stored[f'bounds_lag_{lag}'].copy() for lag in lags]
        costs = stored['costs'].copy()
        origin = np.asarray(stored['map_origin_xy'],dtype=float)
        cell_size = float(stored['cell_size'])
        start = np.asarray(stored['start_world_xy'],dtype=float)
    if (historical.ndim != 2 or origin.shape != (2,) or start.shape != (2,)
            or not np.isfinite(origin).all() or not np.isfinite(start).all()
            or not np.isfinite(cell_size) or cell_size <= 0):
        raise ValueError('invalid map geometry in example.npz')
    if any(m.shape != historical.shape or not np.isin(m,[1,127,255]).all()
           for m in [historical,*maps]):
        raise ValueError('invalid partial occupancy map in example.npz')
    plans = [np.asarray(plan['world'],dtype=float) for plan in metadata['plans']]
    if not plans or any(p.ndim != 2 or p.shape[1] != 2 or not len(p)
                        or not np.isfinite(p).all() for p in plans):
        raise ValueError('invalid fixed plan world coordinates in example.json')
    if any(b.shape != (len(plans),2) for b in bounds):
        raise ValueError('bounds and fixed-plan counts differ')
    preferences = [utility_preferences(b,costs,metadata['gain_weight'],metadata['margin'])
                   for b in bounds]
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if not font_path.is_file(): raise FileNotFoundError(f'Korean figure font missing: {font_path}')
    font_manager.fontManager.addfont(str(font_path))
    font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    cmap = ListedColormap(['#252a34','#939ca8','#f6f7f8'])
    height,width = historical.shape
    extent = [origin[0]-.5*cell_size,origin[0]+(width-.5)*cell_size,
              origin[1]-.5*cell_size,origin[1]+(height-.5)*cell_size]
    frames = []
    png_buffer = io.BytesIO()
    with plt.rc_context({'font.family':font_name,'axes.unicode_minus':False}):
        fig,axes = plt.subplots(1,2,figsize=(13,6.5),dpi=110,
                               gridspec_kw={'width_ratios':[1.1,1]})
        try:
            fig.subplots_adjust(top=.82,bottom=.18,wspace=.33,left=.06,right=.97)
            xmax = max(1.,max(float(b[:,1].max()) for b in bounds)*1.08)
            for lag,observed,intervals,preference in zip(lags,maps,bounds,preferences):
                for ax in axes: ax.clear()
                display = np.where(observed==255,2,np.where(observed==127,1,0))
                axes[0].imshow(display,cmap=cmap,vmin=0,vmax=2,origin='lower',
                               extent=extent,interpolation='nearest')
                for i,points in enumerate(plans):
                    color = plt.get_cmap('tab10')(i%10)
                    axes[0].plot(points[:,0],points[:,1],color=color,linewidth=1.3,alpha=.8)
                    axes[0].scatter(*points[-1],s=17,color=color,zorder=4)
                    axes[0].annotate(f'P{i}',points[-1],xytext=(3,3),
                                     textcoords='offset points',fontsize=8,color=color,
                                     bbox={'facecolor':'white','alpha':.7,'edgecolor':'none','pad':.4})
                axes[0].scatter(*start,color='#df462f',marker='*',s=100,label='Snapshot 위치',zorder=6)
                axes[0].set(title='관측된 partial map · 고정 후보 경로',xlabel='x (m)',ylabel='y (m)')
                axes[0].legend(loc='lower right',fontsize=8)
                new = preference & ~preferences[0]
                winners,losers = new.any(axis=1),new.any(axis=0)
                for i,((lo,hi),(prior_lo,prior_hi)) in enumerate(zip(intervals,bounds[0])):
                    color = '#008c79' if winners[i] else ('#d64f57' if losers[i] else '#2764d8')
                    axes[1].hlines(i,prior_lo,prior_hi,color='#c3c7cd',linewidth=7,zorder=1)
                    axes[1].hlines(i,lo,hi,color=color,linewidth=3,zorder=2)
                    axes[1].plot([lo],[i],marker='|',markersize=12,color=color)
                    axes[1].plot([hi],[i],marker='|',markersize=12,color=color)
                    axes[1].annotate(f'[{lo:.2f}, {hi:.2f}]',(hi,i),xytext=(4,5),
                                     textcoords='offset points',fontsize=7,color=color)
                axes[1].set_yticks(range(len(plans)),[f'P{i} · cost {costs[i]:.2f}' for i in range(len(plans))])
                axes[1].set(ylim=(len(plans)-.5,-.7),xlim=(0,xmax),
                            xlabel='Historical unknown 중 관측 가능한 FREE area (m²)',
                            title=f'Fixed-plan gain bounds · 새 strict preference {int(new.sum())}쌍')
                axes[1].grid(axis='x',alpha=.2)
                fig.suptitle(f'{label} · map {int(map_index)} · seed {int(seed)} · snapshot {snapshot_step}\n'
                             f'추가 관측 lag = {lag} decisions',fontsize=14)
                for text in list(fig.texts)[1:]: text.remove()
                fig.text(.5,.095,'회색: 최초 interval | 초록: 새 preference의 우위 후보 | 빨강: 열위 후보 | 파랑: 그 외',
                         ha='center',fontsize=9)
                fig.text(.5,.045,'기존 trajectory의 sensor replay 진단 · 새 정책의 성능 시험이 아님 · GIF 재생시간은 로봇 시간이 아님',
                         ha='center',fontsize=9,color='#9a3025')
                fig.canvas.draw()
                frames.append(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
            fig.savefig(png_buffer,format='png',dpi=160)
        finally:
            plt.close(fig)
    gif_buffer = io.BytesIO()
    imageio.mimsave(gif_buffer,frames,format='GIF',duration=900,loop=0)
    gifs_dir.mkdir(parents=True,exist_ok=True)
    with gif.open('xb') as output: output.write(gif_buffer.getvalue())
    with final.open('xb') as output: output.write(png_buffer.getvalue())
    return {'gif':str(gif),'final_png':str(final),'lags':lags}
