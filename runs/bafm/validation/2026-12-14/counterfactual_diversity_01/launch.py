"""고정 source로 5,000/500/20 counterfactual 실험을 실행하거나 재개한다."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
RUNTIME=HERE/'runtime'
OUTPUT=ROOT/'runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1'])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    expected=json.loads((HERE/'runtime_source_sha256.json').read_text())
    for rel,digest in expected.items():
        if hashlib.sha256((RUNTIME/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Frozen runtime source changed: {rel}')
    lock=(HERE/'pipeline.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('이미 같은 experiment가 실행 중입니다. status.json과 PID를 확인하세요.')
    # exec 후에도 parent pipeline이 잠금을 보유한다. 별도 resume의 중복 실행을 막는다.
    os.set_inheritable(lock.fileno(),True)
    command=[sys.executable,'-m','bafm.counterfactual_large',
        '--plan',str(HERE/'plan.json'),'--output',str(OUTPUT),
        '--config',str(RUNTIME/'bafm/configs/predictor/diversity.json'),
        '--workers',str(args.workers),'--devices',*args.devices]
    if args.resume:command.append('--resume')
    os.chdir(RUNTIME)
    os.execv(sys.executable,command)


if __name__=='__main__':main()
