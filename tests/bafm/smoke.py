"""Small real-simulator integration check, deliberately not a performance test."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from bafm.config import load
from bafm.runner import episode


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--checkpoint')
    a=p.parse_args()
    for mode in ('classical','static','rerank','online','bafm'):
        cfg=load(); cfg.update(mode=mode,device=a.device,max_steps=2,candidates=4)
        summary,trace,_=episode(cfg,0,7,a.checkpoint)
        assert len(trace)==2 and summary['planning_failures']==0
        assert summary['collision_count']==0 and summary['distance']>0
        assert all(r['gain']>=0 for r in trace)
        print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
