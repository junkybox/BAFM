"""Resume a sweep with complete saved policy episodes; preserve existing results."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo
from bafm.paths import project_path, PROJECT_ROOT
from bafm.config import load


def saved_rows(folder, pairs, expected, checkpoint_hash):
    rows = [json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
    if len(rows) != len(pairs) or {(r['map_index'], r['seed']) for r in rows} != set(pairs):
        raise ValueError(f'{folder}: incomplete episodes; refusing to overwrite saved data')
    actual = json.loads((folder/'config.json').read_text())
    if {k:v for k,v in actual.items() if k!='device'} != {k:v for k,v in expected.items() if k!='device'}:
        raise ValueError(f'{folder}: configuration mismatch')
    if json.loads((folder/'metadata.json').read_text())['checkpoint_sha256'] != checkpoint_hash:
        raise ValueError(f'{folder}: checkpoint mismatch')
    for row in rows:
        trace = json.loads((folder/f"trace_{row['map_index']}_{row['seed']}.json").read_text())
        if len(trace) != row['steps']:
            raise ValueError(f'{folder}: incomplete trace')
    return rows


def visuals_complete(folder, name, m, s, steps):
    from PIL import Image
    stem=f'map_{m}_seed_{s}'
    try:
        marker=json.loads((folder/'visuals'/f'{stem}_replay.json').read_text())
        if marker.get('steps_verified') != steps or not marker.get('coverage_matches'): return False
        for path in (folder/'visuals'/f'{stem}_final.png', folder.parent/'gifs'/f'{name}_{stem}.gif'):
            with Image.open(path) as image: image.verify()
        return True
    except (OSError, ValueError): return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep', required=True);p.add_argument('--checkpoint', required=True)
    p.add_argument('--devices', nargs='+', default=['cuda:0','cuda:1'])
    p.add_argument('--configs', nargs='+', default=['classical','static','rerank','online','bafm'])
    a=p.parse_args();out=project_path(a.sweep);checkpoint=project_path(a.checkpoint)
    # Check host-visible processes before attempting recovery. Run this command
    # on the host; a container PID namespace cannot prove that a run has stopped.
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name)==os.getpid(): continue
        try:
            args=process.joinpath('cmdline').read_bytes().decode().split('\0')
            if 'bafm.sweep' in args and '--output' in args:
                existing=project_path(args[args.index('--output')+1])
                if existing==out: raise RuntimeError(f'Original sweep is still running: PID {process.name}')
        except (OSError, UnicodeError): pass
    # Advisory lock prevents concurrent resume invocations.
    with (out/'resume.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(stage, **extra):
            value=dict(stage=stage,pid=os.getpid(),updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),**extra)
            temp=out/'resume_status.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(out/'resume_status.json')
            print(json.dumps(value),flush=True)
        try:
            reference=out/'classical'
            initial=[json.loads(line) for line in (reference/'episodes.jsonl').read_text().splitlines()]
            maps=sorted({r['map_index'] for r in initial});seeds=sorted({r['seed'] for r in initial})
            pairs=[(m,s) for m in maps for s in seeds]
            cfg=json.loads((reference/'config.json').read_text())
            metadata=json.loads((reference/'metadata.json').read_text())
            if metadata['maps'] != sorted(p.name for p in project_path('maps_test').iterdir()):
                raise ValueError('Map ordering changed')
            if set(seeds)!=set(metadata['seeds']): raise ValueError('Missing seeds in reference')
            with checkpoint.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            runs=[]
            for name in a.configs:
                folder=out/name;expected=load(f'bafm/configs/{name}.json')
                expected.update(max_steps=cfg['max_steps'],coverage_target=cfg['coverage_target'])
                expected_hash=None if name=='classical' else digest
                if not folder.exists():
                    status('evaluation',policy=name)
                    command=[sys.executable,'-m','bafm.runner','--config',f'bafm/configs/{name}.json',
                             '--output',str(folder),'--devices',*a.devices,'--maps',*map(str,maps),
                             '--seeds',*map(str,seeds),'--steps',str(cfg['max_steps']),
                             '--coverage-target',str(cfg['coverage_target']),'--no-save-visuals']
                    if name!='classical': command+=['--checkpoint',str(checkpoint)]
                    subprocess.run(command,check=True,cwd=PROJECT_ROOT)
                rows=saved_rows(folder,pairs,expected,expected_hash)
                from bafm.visualize import save_episode_visuals
                for i,row in enumerate(rows):
                    m,s=row['map_index'],row['seed']
                    if visuals_complete(folder,name,m,s,row['steps']): continue
                    status('rendering',policy=name,map_index=m,seed=s,episode=i+1,total=len(rows))
                    save_episode_visuals(folder,m,s,out/'gifs')
                runs.append(str(folder))
            status('reporting')
            result=subprocess.run([sys.executable,'-m','bafm.report',*runs],check=True,cwd=PROJECT_ROOT,capture_output=True,text=True)
            if (out/'report.json').exists():
                raise ValueError('Report already exists; refusing to overwrite an existing report')
            (out/'report.json').write_text(result.stdout)
            from bafm.visualize import sweep_plot
            sweep_plot(out)
            status('combined_gifs')
            from bafm.compare_gifs import compare_sweep
            destination=compare_sweep(out)
            status('complete',episodes=len(pairs)*len(a.configs),comparisons=str(destination))
        except BaseException as error:
            status('failed',error=repr(error));raise


if __name__=='__main__':main()
