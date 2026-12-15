"""Explicit paired experiments; does not launch unless invoked."""
import argparse
import json
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
import subprocess
import sys
from bafm.coverage import coverage_target


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True); p.add_argument('--dare-checkpoint')
    p.add_argument('--output',required=True); p.add_argument('--device',default='cpu')
    p.add_argument('--devices', nargs='+', help='Parallel evaluation devices, e.g. cuda:0 cuda:1')
    p.add_argument('--maps',nargs='+',default=['0','1','2','3','4'])
    p.add_argument('--seeds',nargs='+',default=['0','1','2','3','4'])
    p.add_argument('--configs',nargs='+',default=['classical','static','rerank','online','bafm'])
    p.add_argument('--save-visuals', action='store_true', default=True, help='Replay every episode into PNG/GIF after evaluation')
    p.add_argument('--no-save-visuals', dest='save_visuals', action='store_false', help='Explicitly disable default replay rendering')
    p.add_argument('--coverage-target', type=coverage_target, default=.95)
    p.add_argument('--steps',type=int,default=256)
    a=p.parse_args(); normalize_args(a); validate_output(a.output); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    from datetime import datetime
    from zoneinfo import ZoneInfo
    (out/'experiment.json').write_text(json.dumps({'started_at':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'timezone':'Asia/Seoul','coverage_target':a.coverage_target},indent=2))
    runs=[]
    for name in a.configs:
        dest=out/name
        cmd=[sys.executable,'-m','bafm.runner','--config',f'bafm/configs/{name}.json','--output',str(dest),
             '--device',a.device,'--coverage-target',str(a.coverage_target),'--steps',str(a.steps),'--maps',*a.maps,'--seeds',*a.seeds]
        if a.devices: cmd += ['--devices', *a.devices]
        if a.save_visuals: cmd += ['--save-visuals', '--gifs-dir', str(out/'gifs')]
        else: cmd += ['--no-save-visuals']
        if name=='dare':
            if not a.dare_checkpoint: p.error('--dare-checkpoint required for dare')
            cmd += ['--checkpoint',a.dare_checkpoint]
        elif name!='classical': cmd += ['--checkpoint',a.checkpoint]
        subprocess.run(cmd,check=True,cwd=PROJECT_ROOT); runs.append(str(dest))
    report=subprocess.run([sys.executable,'-m','bafm.report',*runs],check=True,cwd=PROJECT_ROOT,capture_output=True,text=True)
    (out/'report.json').write_text(report.stdout)
    from bafm.visualize import sweep_plot
    sweep_plot(out)
    if a.save_visuals:
        from bafm.compare_gifs import compare_sweep
        compare_sweep(out)


if __name__=='__main__': main()
