"""Package a complete saved test sweep with one visual folder per episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
import shutil
import multiprocessing


def render_job(job):
    import torch
    torch.set_num_threads(1)
    from bafm.visualize import replay_episode
    from PIL import Image
    source, destination, row, stride, fps = job
    destination = Path(destination)
    final, gif = replay_episode(source, row['map_index'], row['seed'], destination, stride, fps)
    with Image.open(gif) as image:
        frames = image.n_frames
        image.seek(frames-1)
        image.load()
    with Image.open(final) as image:
        image.verify()
    return dict(mode=row['mode'], policy=Path(source).name, map_index=row['map_index'], seed=row['seed'],
                directory=str(destination), gif_frames=frames, verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--fps', type=float, default=5)
    args = parser.parse_args(); normalize_args(args); validate_output(args.output)
    if args.workers<1 or args.stride<1 or args.fps<=0:
        parser.error('workers, stride and fps must be positive')
    source, output = Path(args.sweep).resolve(), Path(args.output).resolve()
    if output == source or source in output.parents:
        parser.error('Output must be outside source sweep and must not already exist')
    policies = [p for p in sorted(source.iterdir()) if p.is_dir() and (p/'episodes.jsonl').exists()]
    if not policies: parser.error('No episode results found')
    shutil.copytree(source, output)
    jobs, inventory, checkpoints = [], [], {}
    for policy in policies:
        rows = [json.loads(line) for line in (policy/'episodes.jsonl').read_text().splitlines()]
        for row in rows:
            episode = output/policy.name/'episodes'/f"map_{row['map_index']:03d}_seed_{row['seed']:03d}"
            episode.mkdir(parents=True, exist_ok=False)
            shutil.copy2(policy/f"trace_{row['map_index']}_{row['seed']}.json", episode/'trace.json')
            (episode/'metrics.json').write_text(json.dumps(row,indent=2))
            # Make each episode independently inspectable without hunting for config files.
            for name in ('config.json','metadata.json'):
                if (policy/name).exists(): shutil.copy2(policy/name,episode/name)
            checkpoint = row.get('checkpoint')
            if checkpoint and checkpoint not in checkpoints:
                path = project_path(checkpoint)
                if path.exists():
                    target = output/'checkpoints'/f'{len(checkpoints):02d}_{path.name}'
                    target.parent.mkdir(exist_ok=True)
                    shutil.copy2(path, target)
                    checkpoints[checkpoint] = str(target.relative_to(output))
            jobs.append((str(policy),str(episode),row,args.stride,args.fps))
            inventory.append((policy.name,row,episode.relative_to(output)))
    from bafm.visualize import sweep_plot
    sweep_plot(source, output/'comparison.png')
    manifest = dict(source=str(source), expected_episodes=len(jobs), completed=[], failures=[],
                    checkpoints=checkpoints, gif_stride=args.stride, gif_fps=args.fps,
                    note='Original metrics copied unchanged. GIFs replay recorded actions; every decision coverage is verified. Rendering excluded from original timing.')
    def save_manifest():
        temp=output/'export_manifest.tmp'
        temp.write_text(json.dumps(manifest,indent=2)); temp.replace(output/'export_manifest.json')
    save_manifest()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(render_job,job):job for job in jobs}
        for future in as_completed(pending):
            job=pending[future]
            try:
                result=future.result()
                episode_dir=Path(result['directory'])
                gif_name=f"{result['policy']}_map_{result['map_index']}_seed_{result['seed']}.gif"
                (output/'gifs').mkdir(exist_ok=True)
                (episode_dir/f"map_{result['map_index']}_seed_{result['seed']}.gif").replace(output/'gifs'/gif_name)
                result['directory']=str(Path(result['directory']).relative_to(output))
                manifest['completed'].append(result)
                print(f"[{len(manifest['completed'])}/{len(jobs)}] {result['mode']} map={result['map_index']} seed={result['seed']} verified",flush=True)
            except Exception as error:
                manifest['failures'].append(dict(directory=job[1],error=repr(error)))
                print(f'FAILED {job[1]}: {error}',flush=True)
            save_manifest()
    lines=['# Complete test results','',f'Source: `{source}`','',
           f"Episodes rendered and verified: {len(manifest['completed'])}/{len(jobs)}.", '',
           '[Comparison chart](comparison.png) · [Aggregate report](report.json) · [Export manifest](export_manifest.json)', '',
           'All GIFs are together in gifs/. Each episode folder contains its final map, trace, metrics, configuration, metadata, and replay verification. Raw policy-level results and reports are retained. Shared checkpoints are copied under `checkpoints/`.', '',
           f'GIFs show every {args.stride} decisions plus the initial and final state; full decision data is preserved in trace.json. Playback speed is not robot time.', '',
           '| Policy | Map | Seed | Animation | Final map | Metrics |','|---|---|---:|---|---|---|']
    for policy,row,directory in inventory:
        stem=f"map_{row['map_index']}_seed_{row['seed']}"
        lines.append(f"| {policy} | {row.get('map_file',row['map_index'])} | {row['seed']} | [GIF](gifs/{policy}_{stem}.gif) | [PNG]({directory}/{stem}_final.png) | [JSON]({directory}/metrics.json) |")
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    if manifest['failures']: raise SystemExit(f"{len(manifest['failures'])} exports failed; see export_manifest.json")
    print(f'Complete: {len(jobs)} episodes saved to {output}',flush=True)


if __name__=='__main__': main()
