"""검증한 sensor replay 한 번으로 개별·통합 comparison GIF를 함께 저장한다.

기존 bafm.compare_gifs.render_pair의 PIL rendering을 재사용한다. 정책별 GIF는
동일 replay의 해당 panel에서 추출하고 실제 마지막 decision 상태에서 끝낸다.
모든 trajectory row를 replay 검증하며 stride는 표시 frame 간격만 조절한다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT=next(path for path in Path(__file__).resolve().parents if (path/'bafm/compare_gifs.py').is_file())
sys.path.insert(0,str(ROOT))

from bafm.compare_gifs import render_pair

DEFAULT_CONFIGS=['static','rerank','bafm','cf_upper','cf_executed','cf_interval','cf_pairwise','dare']


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def same(actual,expected,label,atol=1e-7):
    if not math.isfinite(float(actual)) or not math.isclose(float(actual),float(expected),rel_tol=1e-9,abs_tol=atol):
        raise ValueError(f'{label}: {actual} != {expected}')


def prepare(source,configs,maps,seeds):
    """출력 생성 전에 episode identity·완결성·원본 map·trajectory 거리를 확인한다."""
    import numpy as np
    if not configs or len(set(configs))!=len(configs) or any(Path(name).name!=name or name in ('.','..') for name in configs):
        raise ValueError('configs must be unique direct child directory names')
    all_rows={};metadata={}
    for name in configs:
        folder=source/name;rows={}
        for line in (folder/'episodes.jsonl').read_text(encoding='utf-8').splitlines():
            row=json.loads(line);key=(row['map_index'],row['seed'])
            if key in rows:raise ValueError(f'Duplicate episode summary: {name} {key}')
            rows[key]=row
        all_rows[name]=rows
        path=folder/'metadata.json'
        metadata[name]=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if maps is None and seeds is None:
        keys=set(all_rows[configs[0]])
        if any(set(rows)!=keys for rows in all_rows.values()):raise ValueError('Policy episode sets differ; select explicit maps and seeds')
        pairs=sorted(keys)
    else:
        maps=maps if maps is not None else sorted({key[0] for key in all_rows[configs[0]]})
        seeds=seeds if seeds is not None else sorted({key[1] for key in all_rows[configs[0]]})
        if len(set(maps))!=len(maps) or len(set(seeds))!=len(seeds):raise ValueError('Duplicate maps or seeds')
        pairs=[(m,s) for m in maps for s in seeds]
    if not pairs:raise ValueError('No episodes selected')
    jobs=[];map_hash_cache={}
    for index,seed in pairs:
        if type(index) is not int or type(seed) is not int or min(index,seed)<0:raise ValueError('Map and seed must be nonnegative integers')
        verified=[]
        for name in configs:
            if (index,seed) not in all_rows[name]:raise ValueError(f'Missing episode: {name} map={index} seed={seed}')
            summary=all_rows[name][index,seed]
            training=summary['training_maps']
            if type(training) is not bool:raise ValueError('training_maps must be boolean')
            directory=ROOT/('maps_train' if training else 'maps_test')
            names=sorted(p.name for p in directory.iterdir())
            if not 0<=index<len(names):raise ValueError('Map index would wrap modulo available maps')
            map_name=names[index]
            if summary.get('map_file',map_name)!=map_name:raise ValueError(f'Map filename changed: {name} map={index}')
            map_path=directory/map_name
            if str(map_path) not in map_hash_cache:map_hash_cache[str(map_path)]=sha256(map_path)
            digest=map_hash_cache[str(map_path)]
            declared=metadata[name].get('map_sha256',{})
            if declared and (map_name not in declared or declared[map_name]!=digest):
                raise ValueError(f'Map checksum differs from evaluation: {name} {map_name}')
            trace_path=source/name/f'trace_{index}_{seed}.json'
            trace=json.loads(trace_path.read_text(encoding='utf-8'))
            if summary['steps']!=len(trace):raise ValueError(f'Incomplete trace: {name} {index}/{seed}')
            distance=0.;previous=None
            for step,row in enumerate(trace):
                if row['step']!=step:raise ValueError('Nonconsecutive trace step numbers')
                start=np.asarray(row['location_before'],dtype=float);end=np.asarray(row['executed_target'],dtype=float)
                if start.shape!=(2,) or end.shape!=(2,) or not np.isfinite([start,end]).all():raise ValueError('Invalid trajectory poses')
                if previous is not None and not np.allclose(start,previous,rtol=0,atol=1e-7):raise ValueError('Discontinuous trajectory')
                distance+=float(np.linalg.norm(end-start));same(row['distance'],distance,'Per-step traversal distance')
                if not 0<=row['coverage']<=1:raise ValueError('Invalid recorded coverage')
                previous=end
            same(summary['distance'],distance,'Final traversal distance')
            same(summary['coverage'],trace[-1]['coverage'] if trace else summary['initial_coverage'],'Final coverage',1e-10)
            verified.append(dict(policy=name,steps=len(trace),final_distance_m=distance,
                final_coverage=summary['coverage'],initial_coverage=summary['initial_coverage'],training_maps=training,map_file=map_name,
                map_sha256=digest,map_hash_matched_evaluation=bool(declared),trace_sha256=sha256(trace_path)))
            verified[-1]['summary_sha256']=hashlib.sha256(json.dumps(summary,sort_keys=True).encode()).hexdigest()
        if len({(row['training_maps'],row['map_file'],row['map_sha256']) for row in verified})!=1:
            raise ValueError('Policies refer to different physical maps')
        jobs.append(dict(map_index=index,seed=seed,episodes=verified))
    return jobs


def publish_new(staged,target):
    """Existing GIF는 덮어쓰지 않는다. 가능한 경우 hard link로 원자적으로 게시한다."""
    try:os.link(staged,target)
    except FileExistsError:raise
    except OSError as error:
        import errno
        if error.errno!=errno.EXDEV:raise
        try:
            with Path(target).open('xb') as out,Path(staged).open('rb') as inp:shutil.copyfileobj(inp,out)
        except BaseException:
            # Only remove a file created by this call; an existing destination is preserved.
            if not isinstance(sys.exc_info()[1],FileExistsError) and Path(target).exists():Path(target).unlink()
            raise


def render_job(job):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import classes.env.env as env_module
    source=Path(job['source']);output=Path(job['output']);gifs=source/'gifs'
    pair=(job['map_index'],job['seed']);configs=job['configs'];stride=job['stride'];fps=job['fps']
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f'.render_{pair[0]}_{pair[1]}_',dir=output) as temporary:
        stage=Path(temporary)
        original_env=env_module.Env;instances=[]
        class VerifiedEnv(original_env):
            """Process-local adapter: 기존 PIL helper의 replay를 더 엄격하게 검증한다."""
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.record=job['episodes'][len(instances)];instances.append(self)
                self.trace=json.loads((source/self.record['policy']/f'trace_{pair[0]}_{pair[1]}.json').read_text(encoding='utf-8'))
                self.replayed=0;self.replayed_distance=0.;self.denominator=int(np.count_nonzero(self.ground_truth==255))
                same(np.count_nonzero(self.robot_belief==255)/self.denominator,self.record['initial_coverage'],'Initial replay coverage',1e-10)
            def step(self,target,agent_id):
                if self.replayed>=len(self.trace):raise ValueError('Replay exceeds recorded episode')
                before=self.robot_locations[agent_id].copy();super().step(target,agent_id)
                self.replayed_distance+=float(np.linalg.norm(np.asarray(target)-before))
                row=self.trace[self.replayed]
                same(np.count_nonzero(self.robot_belief==255)/self.denominator,row['coverage'],'Sensor replay coverage',1e-10)
                same(self.replayed_distance,row['distance'],'Sensor replay distance')
                self.replayed+=1
        # Reuse the existing PIL renderer and sensor loop without replaying twice.
        env_module.Env=VerifiedEnv
        try:result=render_pair((str(source),str(stage),pair,configs,stride,fps))
        finally:env_module.Env=original_env
        if len(instances)!=len(configs):raise ValueError('Incomplete policy replay')
        for env in instances:
            if env.replayed!=env.record['steps']:raise ValueError('Truncated sensor playback')
            same(env.replayed_distance,env.record['final_distance_m'],'Final replay distance')
            same(np.count_nonzero(env.robot_belief==255)/env.denominator,env.record['final_coverage'],'Final replay coverage',1e-10)
        del instances
        combined=stage/result['file'];total=max(row['steps'] for row in job['episodes'])
        schedule=list(range(0,total+1,stride))
        if schedule[-1]!=total:schedule.append(total)
        cols=min(3,len(configs));width,height=380,440;header=55
        font_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        font=ImageFont.truetype(str(font_path),16) if font_path.exists() else ImageFont.load_default()
        individual=[]
        with Image.open(combined) as animation:
            if animation.n_frames!=len(schedule):raise ValueError('Combined GIF frame count differs from complete playback schedule')
            for number,episode in enumerate(job['episodes']):
                # The first combined frame at/after this episode ends contains its exact final state.
                last=next(i for i,step in enumerate(schedule) if step>=episode['steps'])
                frames=[];x=(number%cols)*width;y=header+(number//cols)*height
                for frame in range(last+1):
                    animation.seek(frame)
                    canvas=Image.new('RGB',(width,height+header),'#e9edf1');draw=ImageDraw.Draw(canvas)
                    draw.text((10,8),f"Map {pair[0]} | seed {pair[1]} | decision {min(schedule[frame],episode['steps'])}",font=font,fill='black')
                    draw.text((10,29),'Recorded path; display time is not robot time.',font=font,fill='black')
                    canvas.paste(animation.convert('RGB').crop((x,y,x+width,y+height)),(0,header))
                    frames.append(canvas.quantize(colors=128))
                name=f"{episode['policy']}_map_{pair[0]}_seed_{pair[1]}.gif";path=stage/name
                frames[0].save(path,save_all=True,append_images=frames[1:],duration=round(1000/fps),loop=0)
                individual.append(dict(policy=episode['policy'],file=name,display_frames=len(frames),
                    last_actual_step=episode['steps'],final_state_included=True,sha256=sha256(path)))
                del frames
        # Recheck source identity before publishing verified artifacts.
        for episode in job['episodes']:
            if sha256(source/episode['policy']/f'trace_{pair[0]}_{pair[1]}.json')!=episode['trace_sha256']:
                raise ValueError('Trace changed while rendering')
            map_path=ROOT/('maps_train' if episode['training_maps'] else 'maps_test')/episode['map_file']
            if sha256(map_path)!=episode['map_sha256']:raise ValueError('Map changed while rendering')
            summary=next(json.loads(line) for line in (source/episode['policy']/'episodes.jsonl').read_text(encoding='utf-8').splitlines()
                         if (json.loads(line)['map_index'],json.loads(line)['seed'])==pair)
            if hashlib.sha256(json.dumps(summary,sort_keys=True).encode()).hexdigest()!=episode['summary_sha256']:
                raise ValueError('Episode summary changed while rendering')
        for record in individual:publish_new(stage/record['file'],gifs/record['file'])
        publish_new(combined,output/'gifs'/result['file'])
        return dict(map_index=pair[0],seed=pair[1],policies=configs,steps_replayed={r['policy']:r['steps'] for r in job['episodes']},
            frames=len(schedule),individual=individual,combined_file=result['file'],combined_sha256=sha256(combined),
            coverage_verified_every_step=True,final_distance_verified=True,all_final_states_included=True,
            elapsed_seconds=time.perf_counter()-started,episodes=job['episodes'])


def run(args):
    if args.workers<1 or args.stride<1 or not math.isfinite(args.fps) or args.fps<=0:raise ValueError('Positive workers/stride/fps required')
    source=Path(args.sweep).expanduser().resolve();output=Path(args.output).expanduser().resolve()
    if output.exists():raise FileExistsError(f'Comparison output already exists: {output}')
    jobs=prepare(source,args.configs,args.maps,args.seeds)
    individual_dir=source/'gifs'
    for job in jobs:
        for name in args.configs:
            target=individual_dir/f"{name}_map_{job['map_index']}_seed_{job['seed']}.gif"
            if target.exists():raise FileExistsError(f'Individual GIF already exists: {target}')
    output.mkdir(parents=True,exist_ok=False);(output/'gifs').mkdir();individual_dir.mkdir(exist_ok=True)
    manifest=dict(stage='rendering',created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),source=str(source),
        renderer_sha256=sha256(__file__),compare_gifs_sha256=sha256(ROOT/'bafm/compare_gifs.py'),
        policies=args.configs,expected_pairs=len(jobs),stride=args.stride,fps=args.fps,workers=args.workers,
        alignment='decision index; completed policies hold final state only in combined GIF',
        individual_gifs=str(individual_dir),completed=[])
    write_json(output/'manifest.json',manifest);started=time.perf_counter()
    for job in jobs:job.update(source=str(source),output=str(output),configs=args.configs,stride=args.stride,fps=args.fps)
    try:
        with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs)),mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(render_job,job) for job in jobs]
            for future in as_completed(futures):
                record=future.result();manifest['completed'].append(record)
                manifest['completed'].sort(key=lambda row:(row['map_index'],row['seed']))
                manifest['elapsed_seconds']=time.perf_counter()-started;write_json(output/'manifest.json',manifest)
                print(f"GIF {len(manifest['completed'])}/{len(jobs)}: map {record['map_index']}, seed {record['seed']}",flush=True)
        manifest['stage']='complete';manifest['elapsed_seconds']=time.perf_counter()-started;write_json(output/'manifest.json',manifest)
        lines=['# Closed-loop 탐사 comparison GIF','',f"생성일: {manifest['created_at']} (Asia/Seoul)",f'원본 평가: `{source}`','',
            '같은 map/seed의 정책들을 한 화면에서 비교합니다. Frame은 decision index로 맞추며 실제 이동 시간으로 맞춘 영상은 아닙니다.',
            f'모든 trajectory step을 sensor replay하여 coverage를 확인했습니다. 누적·최종 이동 거리, 최종 coverage, map identity 및 trace 완결성을 검증했습니다. 표시만 {args.stride} decisions마다 수행하며 마지막 상태는 항상 포함합니다.',
            '통합 GIF에서는 먼저 종료한 정책이 최종 상태를 유지합니다. 개별 GIF는 각 정책의 실제 종료 상태에서 끝납니다.',
            f'개별 GIF {len(jobs)*len(args.configs)}개는 원본 평가의 [`gifs/`]({os.path.relpath(individual_dir,output)}/)에 모았습니다.',
            '이미 존재하는 결과는 덮어쓰지 않습니다. Map checksum 원본 metadata가 없는 과거 smoke는 현재 파일의 SHA만 기록하며, 과거 실행 당시와의 hash 일치를 주장하지 않습니다.','',
            '| Map | Seed | 통합 GIF |','|---:|---:|---|']
        for row in manifest['completed']:lines.append(f"| {row['map_index']} | {row['seed']} | [비교 보기](gifs/{row['combined_file']}) |")
        (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    except BaseException as error:
        manifest.update(stage='failed',error=repr(error),elapsed_seconds=time.perf_counter()-started)
        write_json(output/'manifest.json',manifest);raise
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--configs',nargs='+',default=DEFAULT_CONFIGS)
    parser.add_argument('--maps',nargs='+',type=int);parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--stride',type=int,default=4)
    parser.add_argument('--fps',type=float,default=5.)
    run(parser.parse_args())


if __name__=='__main__':main()
