"""보존된 5,500 independent rollout과 새로운 test layout의 재현 가능한 계획.

Source는 읽기 전용이다. samples.pt를 열지 않는다. Map 정보는 identity와 split
audit에만 사용하며 test policy performance로 test membership을 선택하지 않는다.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


ROOT=next(p for p in Path(__file__).resolve().parents if (p/'bafm/__init__.py').is_file())
SOURCE=ROOT/'runs/bafm/training/2026-10-22/large_5000_200_01'
AUDIT=ROOT/'bafm/audits/map_overlap_01'
SEED=20261214


def digest_file(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''): value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path,text):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('x',encoding='utf-8') as handle:
        handle.write(text);handle.flush();os.fsync(handle.fileno())
    os.link(temporary,path)  # Atomic no-overwrite publication.
    temporary.unlink()


def build(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    for name in ('plan.json','README_plan.md'):
        if (output/name).exists(): raise FileExistsError(output/name)
    inventory=read_json(AUDIT/'inventory.json')
    bypath={r['path']:r for r in inventory}
    split=read_json(AUDIT/'large_split_20261022.json')
    proposed=read_json(AUDIT/'proposed_split.json')
    near=read_json(AUDIT/'near_matches.json')
    recipe=read_json(SOURCE/'recipe.json');status=read_json(SOURCE/'status.json')
    original_jobs=read_json(SOURCE/'jobs.json')
    if recipe['split']!=split or status['stage']!='complete':
        raise ValueError('Original completed collection/split metadata differs')
    if len(original_jobs)!=5500 or [r['episode_id'] for r in original_jobs]!=list(range(5500)):
        raise ValueError('Expected exactly 5,500 original sequential rollout jobs')
    names={folder:sorted((ROOT/folder).iterdir()) for folder in ('maps_train','maps_test')}
    if [len(names[f]) for f in ('maps_train','maps_test')]!=[4000,100] or len(inventory)!=4100:
        raise ValueError('Map corpus changed; rebuild map audit first')
    for row in inventory:
        path=ROOT/row['path']
        if digest_file(path)!=row['file_sha256']:
            raise ValueError(f'Map bytes differ from audited inventory: {path}')
        if names[row['folder']][row['index']]!=path:
            raise ValueError('Audited lexicographic map ordering changed')
    partition_paths={p:set(split[p]) for p in ('train','validation')}
    layout_sets={p:{bypath[f]['layout_sha256'] for f in paths} for p,paths in partition_paths.items()}
    if layout_sets['train'] & layout_sets['validation']:
        raise ValueError('Original train/validation canonical layout leakage')
    expected={'train':5000,'validation':500,'test':20}
    jobs=[];counts=Counter();layout_counts=defaultdict(Counter);map_counts=defaultdict(Counter)
    trajectory_counts=defaultdict(Counter);identities=set();missing=[];fallbacks=Counter()
    successful=Counter();steps=Counter();hash_files=0;hash_bytes=0
    for original in original_jobs:
        episode_id=original['episode_id'];partition=original['partition']
        if partition not in partition_paths: raise ValueError('Unexpected original partition')
        folder=SOURCE/'episodes'/f'{episode_id:06d}'
        summary_path=folder/'episodes.jsonl';config_path=folder/'config.json'
        raw=summary_path.read_bytes()
        if not raw.endswith(b'\n') or len(raw.splitlines())!=1:
            raise ValueError(f'Expected one complete episode summary: {summary_path}')
        summary=json.loads(raw)
        cfg=read_json(config_path)
        if (summary['episode_id']!=episode_id or summary['partition']!=partition
                or not summary['training_maps'] or summary['mode']!='classical'
                or cfg['mode']!='classical'):
            raise ValueError(f'Original rollout identity/config mismatch: {folder}')
        index,seed=int(summary['map_index']),int(summary['seed'])
        if not 0<=index<len(names['maps_train']): raise ValueError('Actual map index invalid')
        path=names['maps_train'][index]
        relative=str(path.relative_to(ROOT));info=bypath[relative]
        if summary['map_file']!=path.name or relative not in partition_paths[partition]:
            raise ValueError('Actual fallback map crossed split membership')
        attempts=[original['map_index'],*original['fallback_map_indices']]
        matches=[i for i,m in enumerate(attempts) if m==index and seed==original['seed']+i*1000003]
        if len(matches)!=1: raise ValueError('Actual map/seed does not match recorded fallback schedule')
        fallbacks[matches[0]]+=1
        identity=(index,seed)
        if identity in identities: raise ValueError('Repeated actual map/seed rollout identity')
        identities.add(identity)
        trace_path=folder/f'trace_{index}_{seed}.json'
        gif_path=SOURCE/'gifs'/f'{partition}_episode_{episode_id:06d}.gif'
        replay_path=folder/f'map_{index}_seed_{seed}_replay.json'
        final_path=folder/f'map_{index}_seed_{seed}_final.png'
        source_paths=[summary_path,config_path,trace_path,gif_path,replay_path,final_path]
        if any(not p.is_file() for p in source_paths):
            raise FileNotFoundError(f'Incomplete original rollout artifacts: {folder}')
        replay=read_json(replay_path)
        if not replay.get('coverage_matches') or replay['steps_verified']!=summary['steps']:
            raise ValueError('Original sensor replay validation mismatch')
        with gif_path.open('rb') as handle:
            if handle.read(6) not in (b'GIF87a',b'GIF89a'): raise ValueError('Invalid original GIF header')
        trace_bytes=trace_path.read_bytes();trace=json.loads(trace_bytes)
        if not trace or len(trace)!=summary['steps']:
            raise ValueError('Saved rollout must contain its complete nonempty decision sequence')
        cumulative=0.;prior_target=None;prior_coverage=float(summary['initial_coverage'])
        coordinates=[]
        for step,row in enumerate(trace):
            if row['step']!=step: raise ValueError('Nonsequential source trace')
            location,target=row['location_before'],row['executed_target']
            if (len(location)!=2 or len(target)!=2
                    or not all(math.isfinite(float(v)) for v in [*location,*target,row['gain'],row['coverage'],row['distance']])):
                raise ValueError('Invalid finite trajectory record')
            if prior_target is not None and location!=prior_target:
                raise ValueError('Discontinuous source trajectory')
            cumulative+=math.hypot(target[0]-location[0],target[1]-location[1])
            if (not math.isclose(cumulative,row['distance'],rel_tol=1e-9,abs_tol=1e-6)
                    or row['gain']<0 or not prior_coverage-1e-10<=row['coverage']<=1+1e-10):
                raise ValueError('Source distance/observed gain/coverage inconsistency')
            coordinates.append([location,target])
            prior_target=target;prior_coverage=row['coverage']
        if (not math.isclose(prior_coverage,summary['coverage'],rel_tol=0,abs_tol=1e-10)
                or not math.isclose(cumulative,summary['distance'],rel_tol=1e-9,abs_tol=1e-6)):
            raise ValueError('Terminal trace/summary mismatch')
        trajectory_hash=hashlib.sha256(json.dumps(coordinates,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        hashes={str(summary_path):hashlib.sha256(raw).hexdigest(),str(trace_path):hashlib.sha256(trace_bytes).hexdigest()}
        for source_path in source_paths:
            hashes.setdefault(str(source_path),digest_file(source_path))
            hash_bytes+=source_path.stat().st_size;hash_files+=1
        job=dict(episode_id=episode_id,partition=partition,source_kind='saved',map_directory='maps_train',
            map_index=index,map_id=index,map_path=relative,layout_sha256=info['layout_sha256'],
            file_sha256=info['file_sha256'],seed=seed,source_dir=str(folder),summary_path=str(summary_path),
            config_path=str(config_path),trace_path=str(trace_path),gif_path=str(gif_path),source_sha256=hashes,
            source_steps=len(trace),source_trajectory_sha256=trajectory_hash)
        jobs.append(job);counts[partition]+=1;steps[partition]+=len(trace)
        layout_counts[partition][info['layout_sha256']]+=1;map_counts[partition][relative]+=1
        trajectory_counts[partition][(info['layout_sha256'],trajectory_hash)]+=1
        successful[partition]+=int(summary['success95'])
        if len(jobs)%500==0: print(json.dumps({'saved_episodes_verified':len(jobs),'source_files_hashed':hash_files}),flush=True)
    if any(counts[p]!=expected[p] for p in partition_paths) or sum(steps.values())!=status['decisions']:
        raise ValueError('Original rollout count/decision count mismatch')
    if any(set(layout_counts[p])!=layout_sets[p] for p in partition_paths):
        raise ValueError('Actual source layouts differ from original partition coverage')
    # Evaluation history grew since the old audit; old "unseen indices 5..99" is stale.
    known_test_used=set(range(10));history_files=[]
    for source in sorted((ROOT/'runs/bafm/evaluation').rglob('episodes.jsonl')):
        for line in source.read_text().splitlines():
            row=json.loads(line)
            if not row.get('training_maps',False): known_test_used.add(int(row['map_index']))
        history_files.append(str(source))
    known_layouts={bypath[str(names['maps_test'][i].relative_to(ROOT))]['layout_sha256'] for i in known_test_used}
    near_by_index={r['test_index']:r for r in near}
    threshold=float(proposed['near_threshold'])
    eligible=[]
    for index,path in enumerate(names['maps_test']):
        info=bypath[str(path.relative_to(ROOT))];match=near_by_index[index]
        if (index not in known_test_used and info['layout_sha256'] not in known_layouts
                and info['layout_sha256'] not in layout_sets['train']|layout_sets['validation']
                and not match['flagged'] and max(r['normalized_free_iou'] for r in match['nearest'])<threshold):
            eligible.append(index)
    if len(eligible)<expected['test']: raise ValueError('Too few eligible test layouts')
    chosen=sorted(np.random.default_rng(SEED).choice(eligible,size=expected['test'],replace=False).tolist())
    test_config=ROOT/'bafm/configs/classical.json'
    for ordinal,index in enumerate(chosen):
        path=names['maps_test'][index];info=bypath[str(path.relative_to(ROOT))]
        jobs.append(dict(episode_id=5500+ordinal,partition='test',source_kind='new',map_directory='maps_test',
            map_index=index,map_id=1000000+index,map_path=info['path'],layout_sha256=info['layout_sha256'],
            file_sha256=info['file_sha256'],seed=700000+ordinal,config_path=str(test_config),
            config_sha256=digest_file(test_config),max_steps=256,coverage_target=.95))
    summary={p:dict(episodes=counts[p],map_files=len(map_counts[p]),canonical_layouts=len(layout_counts[p]),
        decisions=steps[p],success95_episodes=successful[p],
        episodes_per_layout=dict(sorted(Counter(layout_counts[p].values()).items())),
        unique_layout_and_trajectory_pairs=len(trajectory_counts[p]),
        repeated_layout_and_trajectory_episodes=sum(n-1 for n in trajectory_counts[p].values())) for p in partition_paths}
    provenance_paths=[AUDIT/name for name in ('inventory.json','large_split_20261022.json','near_matches.json','proposed_split.json')]
    provenance_paths += [SOURCE/name for name in ('recipe.json','jobs.json','status.json','training/training.json')]
    inventory_counts={folder:dict(files=len(names[folder]),canonical_layouts=len({r['layout_sha256'] for r in inventory if r['folder']==folder})) for folder in names}
    plan=dict(schema='counterfactual_episode_plan_v1',complete=True,date_kst='2026-12-14',seed=SEED,
        snapshot_limit=8,snapshot_selection='uniform_decision_indices_including_endpoints',feedback_lag=4,candidates=16,
        expected_episodes=expected,minimum_training_episodes=5000,minimum_epochs=200,jobs=jobs,
        training_data_reuse='5,000 separately collected historical training episodes reused; not 5,000 newly executed episodes',
        inventory=inventory_counts,source_provenance=dict(original_collection=str(SOURCE),
            inventory_files_hash_verified=4100,original_rollout_files_hashed=hash_files,
            original_rollout_bytes_hashed=hash_bytes,source_artifacts_sha256={str(p):digest_file(p) for p in provenance_paths},
            original_decisions=status['decisions'],saved_gifs_verified_headers=5500,
            original_replay_audits_verified=5500,actual_rollout_identities=len(identities),
            fallback_attempt_counts=dict(sorted(fallbacks.items())),partition_summary=summary,
            trajectory_hash_definition='layout hash paired with SHA256 of ordered [location_before,executed_target]; excludes seed and timing',
            audit_scope='Archive hashes, complete traces, coordinates, distance, gain sign, coverage, split membership, prior replay audit; no new sensor replay in this plan builder'),
        known_test_used=sorted(known_test_used),evaluation_history_files_checked=len(history_files),
        eligible_test_indices=eligible,selected_test_indices=chosen,
        test_selection=dict(seed=SEED,method='numpy.default_rng(seed).choice(eligible,20,replace=False), then sorted',
            source='classical; one fresh rollout per selected test layout; fixed test start',
            criterion='exclude all previously evaluated indices and their canonical aliases; no train/validation canonical overlap; cached near-match flag false and shortlisted maximum normalized free IoU below threshold',
            near_threshold=threshold,near_screen_path=str(AUDIT/'near_matches.json'),
            limitations='Cached screen uses 32px shortlist and 128px refined IoU under D4; not an exhaustive proof of generator/source-family independence. Membership is independent of policy performance.'),
        cold_start_protocol=['New predictor initialization; no weights from development-map integration reused.',
            'All executed/interval/pairwise arms share architecture, initialization per model seed, rollout inputs and batch order.',
            'Original 905/100 canonical layout partition retained; validation labels never enter optimizer training.',
            'No test oracle or test performance for checkpoint/hyperparameter selection; read evaluator oracle only after freezing checkpoints.',
            'If later deployed online, reset adaptation buffer and model state to the same checkpoint at every test episode.'],
        limitations=['Original episodes are reused historical observations, not newly collected experiments.',
            'Maps are grouped by exact cropped D4 occupancy; source-generator lineage and near similarity within train/validation remain unverified.',
            'Test indices 0..9 are development history. The original audit list of untouched 5..99 is superseded.',
            'One deterministic classical test rollout per map avoids falsely treating identical fixed-start trajectories under different seeds as independent tests.',
            'Existing 5,000/500 source GIF files are preserved. Byte/header audit does not re-decode every archived GIF frame.'],
        builder_sha256=digest_file(Path(__file__)))
    content=json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    write_new(output/'plan.json',content)
    train,val=summary['train'],summary['validation']
    readme=f'''# 환경 다양성 확대를 위한 Counterfactual predictor 학습 계획

기존 2026-10-22에 각각 독립 실행한 **training 5,000 episodes와 validation 500 episodes**를 재사용합니다. 새로운 training rollout 5,000개를 실행했다는 뜻이 아닙니다. Predictor는 development-map integration checkpoint를 이어받지 않고 새로 초기화하며, 학습은 **200 epochs 이상**으로 계획합니다.

| Partition | Episodes | Canonical layouts | Map files | 수집 상태 |
|---|---:|---:|---:|---|
| Train | 5,000 | {train['canonical_layouts']} | {train['map_files']} | 기존 raw trajectory 재사용 |
| Validation | 500 | {val['canonical_layouts']} | {val['map_files']} | 기존 raw trajectory 재사용 |
| Test | 20 | 20 | 20 | 아직 실행하지 않은 classical rollout 계획 |

Map corpus 4,100개 파일의 SHA256이 기존 inventory와 일치합니다. maps_train 4,000개 파일은 1,005개의 canonical layout이며, original production split의 train 905 / validation 100 layout을 유지합니다. 이 두 partition의 exact D4 layout overlap은 0입니다. 전체 maps_train과 maps_test 사이에도 해당 exact layout overlap은 없습니다. 최초 8-map pilot의 validation 누수와 2026-10-22 production split은 서로 구별해야 합니다.

Source episode {sum(counts.values()):,}개의 config·summary·trace·GIF·기존 replay audit·최종 PNG 총 {hash_files:,}개 파일을 hash했습니다. 총 {sum(steps.values()):,} decisions의 sequence, location continuity, distance, gain 부호, coverage와 summary를 검사했습니다. 기존 sensor replay audit {sum(counts.values()):,}개도 확인했습니다. **이번 plan 작성은 sensor replay를 새로 실행한 작업은 아닙니다.** 원본 GIF는 header와 bytes hash를 확인했으며 모든 frame을 다시 decoding한 것은 아닙니다.

Source train/validation의 같은 layout+trajectory hash 중복 episode 수는 각각 {train['repeated_layout_and_trajectory_episodes']} / {val['repeated_layout_and_trajectory_episodes']}입니다. episode들은 별도 seed로 수집됐지만 동일 layout과 유사 경로에서 나온 samples를 독립 환경으로 취급하면 안 됩니다. 각 source job의 실제 map/seed를 사용하고 fallback 역시 원래 partition 내부였는지 확인했습니다. samples.pt는 열지 않았습니다.

기존 evaluation 기록 {len(history_files)}개를 확인한 결과 test indices 0..9는 이미 사용되었습니다. 과거 audit의 ‘5..99 untouched’ 표기는 현재 그대로 사용할 수 없습니다. 이번 test는 기존 사용 index와 canonical alias, train/validation overlap, near-match flag를 제외한 {len(eligible)}개 후보에서 seed {SEED}로 20개를 선택했습니다.

선택한 raw test indices: `{chosen}`.

Test는 map당 classical rollout 한 번이며 seed는 `700000 + 선택 ordinal`, max_steps는 256, coverage target은 95%입니다. Fixed test start에서 deterministic classical trajectory를 다른 seed 이름으로 반복하여 독립 test를 부풀리지 않습니다. 새 test의 global map_id는 `1000000 + raw map_index`여서 maps_train index와 혼동하지 않습니다.

각 episode의 전체 decision 구간에서 최대 8개의 snapshot을 균등 선택합니다. Feedback lag는 4이며 episode 끝에서 lag를 확보하지 못하면 censored로 유지합니다. 마지막 즉시 실행 feedback은 계속 사용합니다. 모든 비교군은 동일 입력·같은 CNN·동일 model seed 초기화와 batch 순서를 사용합니다. Exact geometry bounds와 learned predictor의 역할을 구분하고, oracle는 optimizer나 checkpoint 선택에 사용하지 않습니다.

Near-match screen은 기존 32×32 shortlist와 128×128 D4 normalized IoU 검사({threshold:.2f} threshold)입니다. Generator lineage나 source-family 독립성을 완전히 증명하는 검사가 아닙니다. 실제 학습·새 test 완료 여부는 이후 status와 결과로 확인해야 합니다.

- [Episode job plan 및 source hash](plan.json)
- [재현 script](build_plan.py)

재현 시 기존 plan을 덮어쓰지 않도록 새로운 output 폴더를 지정합니다.

```bash
cd /home3/mjk/BAFM
/home3/mjk/anaconda3/envs/env_dare/bin/python -B \\
  runs/bafm/validation/2026-12-14/counterfactual_diversity_01/build_plan.py \\
  --output /tmp/bafm_diversity_plan_recheck
```
'''
    write_new(output/'README_plan.md',readme)
    return {'saved_episodes':dict(counts),'source_decisions':dict(steps),'partition_summary':summary,
            'selected_test_indices':chosen,'source_files_hashed':hash_files,'plan':str(output/'plan.json')}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    print(json.dumps(build(args.output),ensure_ascii=False),flush=True)
