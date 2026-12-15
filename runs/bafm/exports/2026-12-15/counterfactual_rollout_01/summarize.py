"""완료된 closed-loop 95% coverage sweep을 읽고 비교 보고서를 만든다.

명시한 config/map/seed Cartesian grid가 완성되어야 실행한다. 원본 파일을
변경하거나 policy를 실행하지 않는다. 기존 보고서는 덮어쓰지 않는다.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import numpy as np


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a,b):return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-7)


def bootstrap(rows,key,samples=10000,seed=20261215):
    """Map을 resample하고 그 map의 모든 이용 가능한 seed를 함께 보존한다."""
    usable=[r for r in rows if r.get(key) is not None]
    if not usable:return dict(n=0,maps=0,mean=None,ci95=None)
    maps=sorted({r['map_index'] for r in usable})
    groups=[np.asarray([r[key] for r in usable if r['map_index']==m],dtype=float) for m in maps]
    sums=np.asarray([g.sum() for g in groups]);counts=np.asarray([len(g) for g in groups])
    require(np.isfinite(sums).all(),'비유한 metric')
    ci=None
    if len(maps)>1:
        indices=np.random.default_rng(seed).integers(len(maps),size=(samples,len(maps)))
        draws=sums[indices].sum(1)/counts[indices].sum(1)
        ci=np.quantile(draws,[.025,.975]).tolist()
    return dict(n=len(usable),maps=len(maps),mean=float(sums.sum()/counts.sum()),ci95=ci)


def validate_episode(summary,trace,config):
    require(len(trace)==summary['steps'],'Trace 길이가 summary와 다름')
    require(close(config.get('coverage_target',.95),.95) and close(summary.get('coverage_target',.95),.95),
            '이 도구는 95%에서 종료하는 protocol 전용이다')
    initial=summary['initial_coverage'];require(0<=initial<=1,'잘못된 initial coverage')
    first=0 if initial>=.95 else None
    distance=0.;previous_coverage=initial;visited=set();redundant=0.
    total=summary.get('total_free_cells')
    for i,row in enumerate(trace):
        require(row['step']==i,'Trace step 누락/중복')
        location=np.asarray(row['location_before'],float);target=np.asarray(row['executed_target'],float)
        require(location.shape==(2,) and target.shape==(2,) and np.isfinite([location,target]).all(),'잘못된 executed coordinates')
        if i:require(np.array_equal(location,trace[i-1]['executed_target']),'불연속 trajectory')
        length=float(np.linalg.norm(target-location));distance+=length
        edge=tuple(sorted((tuple(location),tuple(target))))
        if edge in visited:redundant+=length
        visited.add(edge)
        require(close(distance,row['distance']),'Trace travel distance 불일치')
        require(close(redundant,row['redundant_distance']),'Trace redundant distance 불일치')
        require(previous_coverage-1e-10<=row['coverage']<=1+1e-10,'Coverage가 감소하거나 범위를 벗어남')
        previous_coverage=row['coverage']
        require(row['gain']>=-1e-8,'음의 newly observed gain')
        require(all(math.isfinite(float(row[k])) and row[k]>=0 for k in ('inference_seconds','planning_seconds','time')),
                '잘못된 timing 기록')
        reached=(100*(total-row['remaining_free_cells'])>=95*total if total is not None and 'remaining_free_cells' in row else row['coverage']>=.95)
        if first is None and reached:first=i+1
    success=first is not None
    require(success==bool(summary['success95']),'Stored success95와 실제 crossing 불일치')
    require(not success or first==len(trace),'95% 이후 계속 실행한 trace는 별도 milestone 분석이 필요함')
    last=trace[-1] if trace else dict(distance=0.,time=0.,coverage=initial)
    for observed,key in [('distance','distance'),('time','modeled_time'),('coverage','coverage')]:
        require(close(last[observed],summary[key]),f'Summary/trace {key} 불일치')
    for name,key in [('distance95','distance'),('time95','time')]:
        expected=last[key] if success else None
        require((summary[name] is None)==(expected is None),f'{name} success mismatch')
        if expected is not None:require(close(summary[name],expected),f'{name} first crossing 불일치')
    failures=int(summary['planning_failures']);collisions=int(summary['collision_count'])
    require(failures>=0 and collisions>=0,'음의 failure/collision count')
    inference=np.asarray([r['inference_seconds'] for r in trace],float)
    planning=np.asarray([r['planning_seconds'] for r in trace],float)
    adapt=float(summary['adaptation_seconds']);require(math.isfinite(adapt) and adapt>=0,'잘못된 adaptation overhead')
    gain=sum(r['gain'] for r in trace);efficiency=gain/max(distance,1e-9)
    require(close(summary['efficiency'],efficiency),'Efficiency 불일치')
    risks=[float(r['observed_components'][3]) for r in trace if 'observed_components' in r]
    row=dict(map_index=summary['map_index'],map_file=summary.get('map_file'),seed=summary['seed'],
        success95=success,distance95=summary['distance95'],time95=summary['time95'],
        distance=distance,modeled_time=float(summary['modeled_time']),travel_time=distance/config['speed'],
        coverage=float(summary['coverage']),initial_coverage=initial,gain_m2=float(gain),efficiency=float(efficiency),
        redundant_distance=redundant,steps=len(trace),collision_count=collisions,planning_failures=failures,
        fallbacks=int(summary['fallbacks']),stop_reason=summary['stop_reason'],
        inference_seconds=float(inference.sum()),inference_mean_ms=float(inference.mean()*1000) if len(trace) else 0.,
        inference_p95_ms=float(np.quantile(inference,.95)*1000) if len(trace) else 0.,
        planning_seconds=float(planning.sum()),adaptation_seconds=adapt,
        logged_compute_seconds=float(planning.sum())+adapt,
        belief_risk_proxy_sum=sum(risks) if len(risks)==len(trace) else None,
        belief_risk_proxy_mean=float(np.mean(risks)) if risks else None)
    return row


METRICS=('success95','distance95','time95','distance','modeled_time','travel_time','coverage','gain_m2','efficiency',
         'redundant_distance','steps','inference_mean_ms','inference_p95_ms','inference_seconds','planning_seconds',
         'adaptation_seconds','logged_compute_seconds','belief_risk_proxy_mean')


def aggregate(rows):
    return dict(episodes=len(rows),successes=sum(r['success95'] for r in rows),
        metrics={k:bootstrap(rows,k) for k in METRICS},
        **{k:sum(r[k] for r in rows) for k in ('collision_count','planning_failures','fallbacks')},
        collision_episodes=sum(r['collision_count']>0 for r in rows),
        planning_failure_episodes=sum(r['planning_failures']>0 for r in rows),
        stop_reasons={reason:sum(r['stop_reason']==reason for r in rows) for reason in sorted({r['stop_reason'] for r in rows})})


def pair_rows(rows,reference,paths,reference_paths):
    baseline={(r['map_index'],r['seed']):r for r in reference};out=[]
    for row in rows:
        key=row['map_index'],row['seed'];b=baseline[key]
        common=row['success95'] and b['success95']
        relative=common and b['distance95']>0
        out.append(dict(map_index=key[0],seed=key[1],joint_success=common,
            distance95_difference=row['distance95']-b['distance95'] if common else None,
            distance95_reduction_pct=100*(1-row['distance95']/b['distance95']) if relative else None,
            time95_difference=row['time95']-b['time95'] if common else None,
            success_difference=int(row['success95'])-int(b['success95']),
            total_distance_difference=row['distance']-b['distance'],
            total_time_difference=row['modeled_time']-b['modeled_time'],
            compute_difference=row['logged_compute_seconds']-b['logged_compute_seconds'],
            collision_difference=row['collision_count']-b['collision_count'],
            planning_failure_difference=row['planning_failures']-b['planning_failures'],
            equal_executed_path=paths[key]==reference_paths[key]))
    good=[(r,baseline[r['map_index'],r['seed']]) for r in rows if r['success95'] and baseline[r['map_index'],r['seed']]['success95']]
    denominator=sum(b['distance95'] for r,b in good)
    return dict(paired_episodes=len(out),joint_success_episodes=sum(r['joint_success'] for r in out),
        equal_executed_paths=sum(r['equal_executed_path'] for r in out),
        ratio_of_mean_distances_reduction_pct=100*(1-sum(r['distance95'] for r,b in good)/denominator) if denominator>0 else None,
        metrics={k:bootstrap(out,k) for k in ('distance95_difference','distance95_reduction_pct','time95_difference',
            'success_difference','total_distance_difference','total_time_difference','compute_difference',
            'collision_difference','planning_failure_difference')},rows=out)


def diagnostic_summary(traces):
    """Controller가 같은 belief에서 기록한 scalar diagnostics만 집계한다."""
    values={};errors=[];relative_errors=[];scored=0;fallbacks=0
    for trace in traces:
        for row in trace:
            if 'cf_predicted_gain' in row:
                scored+=1
                if row['cf_predicted_gain'] is None:
                    require(row.get('fallback',False),'Prediction은 fallback에서만 누락될 수 있음')
                    fallbacks+=1
                else:
                    prediction=float(row['cf_predicted_gain']);upper=float(row['cf_gain_upper'])
                    require(np.array_equal(row['cf_selected_edge'],row['executed_target']),
                            'Prediction의 first edge와 실제 실행 edge가 다름')
                    require(-1e-5<=prediction<=upper+1e-4 and row['gain']<=upper+1e-4,
                            'One-scan gain의 geometric upper bound 위반')
                    errors.append(prediction-row['gain'])
                    if upper>0:relative_errors.append((prediction-row['gain'])/upper)
            for key,value in row.items():
                if key.startswith(('cf_','counterfactual_','predictor_')) and isinstance(value,(bool,int,float)):
                    require(math.isfinite(value),'비유한 controller diagnostic')
                    values.setdefault(key,[]).append(value)
    result={k:dict(n=len(v),sum=float(sum(v)),mean=float(np.mean(v)),minimum=float(min(v)),maximum=float(max(v)))
            for k,v in sorted(values.items())}
    if scored:
        result['executed_scan_prediction']=dict(steps=scored,scored_executed_steps=len(errors),
            excluded_fallback_steps=fallbacks,rmse_m2=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            mae_m2=float(np.mean(np.abs(errors))) if errors else None,
            bias_m2=float(np.mean(errors)) if errors else None,
            upper_normalized_mae=float(np.mean(np.abs(relative_errors))) if relative_errors else None,
            note='실제로 선택하여 실행한 edge에 한정한 on-policy error이며 모든 후보의 prediction 품질 비교가 아니다.')
    return result


def assess(source,names,maps,seeds,references=None,candidate=None):
    source=Path(source).resolve();hashes={}
    require(names and len(names)==len(set(names)) and all(re.fullmatch(r'[A-Za-z0-9_-]+',n) for n in names),'잘못된 config names')
    require(maps and seeds and len(maps)==len(set(maps)) and len(seeds)==len(set(seeds)),'중복/빈 map 또는 seed')
    expected={(m,s) for m in maps for s in seeds}
    def read(path,lines=False):
        raw=path.read_bytes();hashes[str(path)]=hashlib.sha256(raw).hexdigest()
        if lines:require(bool(raw) and raw.endswith(b'\n'),f'미완료 JSONL: {path}')
        return [json.loads(v) for v in raw.splitlines()] if lines else json.loads(raw)
    experiment=read(source/'experiment.json') if (source/'experiment.json').exists() else read(source/'protocol.json')
    if (source/'report.json').exists():
        completed=read(source/'report.json')
        if 'runs' in completed:require({Path(n).name for n in completed['runs']}==set(names),'Completed report config mismatch')
    configs={};metadata={};data={};paths={};diagnostics={};provenance={};initial=None;shared=None;flow_hashes=set()
    for name in names:
        folder=source/name;configs[name]=read(folder/'config.json');metadata[name]=read(folder/'metadata.json')
        cfg=configs[name];rows=read(folder/'episodes.jsonl',True)
        pairs=[(r['map_index'],r['seed']) for r in rows]
        require(len(pairs)==len(set(pairs)) and set(pairs)==expected,f'{name}: 누락/중복/예상외 episode')
        current={pair:(r.get('map_file'),r['initial_coverage'],r['training_maps']) for pair,r in zip(pairs,rows)}
        if initial is not None:require(initial==current,'Paired map/seed/initial belief 불일치')
        initial=current
        protocol={k:cfg.get(k) for k in ('coverage_target','max_steps','radius','speed','max_frontiers')}
        if shared is not None:require(shared==protocol,'평가 종료/safety/speed/frontier cap 조건 불일치')
        shared=protocol
        require(set(metadata[name]['seeds'])==set(seeds),f'{name}: metadata seeds 불일치')
        if cfg.get('mode') not in (None,'classical','dare'):
            digest=metadata[name].get('checkpoint_sha256')
            require(isinstance(digest,str) and len(digest)==64,f'{name}: Flow checkpoint hash 누락')
            flow_hashes.add(digest)
        if cfg.get('mode','').startswith('cf_'):
            recorded=[dict(checkpoints=r.get('predictor_sha256'),protocol=r.get('predictor_protocol_sha256')) for r in rows]
            require(all(r==recorded[0] for r in recorded),f'{name}: Predictor recipe가 episode 사이에서 변경됨')
            provenance[name]=recorded[0]
            if cfg['mode']=='cf_upper':
                require(recorded[0]==dict(checkpoints={},protocol=None),'cf_upper에 learned checkpoint가 있음')
            else:
                predictor_hashes=recorded[0]['checkpoints'];protocol=recorded[0]['protocol']
                require(isinstance(predictor_hashes,dict) and set(predictor_hashes)=={'0','1','2'} and
                        all(isinstance(v,str) and len(v)==64 for v in predictor_hashes.values()),'Predictor 3-seed ensemble hashes 누락')
                require(isinstance(protocol,str) and len(protocol)==64,'Predictor training protocol hash 누락')
        data[name]=[];paths[name]={};traces=[]
        for summary in rows:
            trace=read(folder/f"trace_{summary['map_index']}_{summary['seed']}.json")
            row=validate_episode(summary,trace,cfg);row['algorithm']=name;data[name].append(row)
            key=row['map_index'],row['seed'];paths[name][key]=[r['executed_target'] for r in trace];traces.append(trace)
        diagnostics[name]=diagnostic_summary(traces)
    require(len(flow_hashes)<=1,'Learned policies의 Flow checkpoint가 서로 다름')
    references=references or names
    require(set(references)<=set(names),'Reference config 누락')
    require(candidate is None or candidate in names,'Candidate config 누락')
    algorithms={n:aggregate(data[n]) for n in names}
    comparisons={n:{b:pair_rows(data[n],data[b],paths[n],paths[b]) for b in references if b!=n} for n in names}
    for path,digest in hashes.items():require(sha(path)==digest,f'읽는 중 source 변경: {path}')
    budgets={n:{k:configs[n].get(k) for k in ('mode','candidates','horizon','rerank_extra_samples','adapt_samples',
        'adapt_steps','adapt_frequency','execution_control','predictor_dir','predictor_checkpoint','counterfactual_checkpoint')} for n in names}
    return dict(source=str(source),assessed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),experiment=experiment,
        expected_configs=names,maps=sorted(maps),seeds=sorted(seeds),episodes_per_config=len(expected),
        independent_map_clusters=len(maps),coverage_target=.95,candidate=candidate,protocol=shared,
        configs=configs,metadata=metadata,computational_budgets=budgets,algorithms=algorithms,
        recorded_predictor_provenance=provenance,
        comparisons=comparisons,controller_diagnostics=diagnostics,
        per_map={n:{str(m):aggregate([r for r in data[n] if r['map_index']==m]) for m in maps} for n in names},
        episodes=[r for n in names for r in data[n]],source_sha256=hashes,
        bootstrap=dict(unit='map, retaining all available paired seeds',samples=10000,seed=20261215,
            missingness='95% distance/time require joint success; failure episodes remain in success/safety/total-travel comparisons'),
        limitations=['총 distance와 modeled time은 failure도 포함한다. 조기 실패의 짧은 이동 거리를 효율 개선으로 해석하지 않는다.',
            'Distance95/time95는 성공 조건부 결과다. 공통 성공 수와 모든 episode의 성공률을 함께 확인한다.',
            'Map 단위 bootstrap은 source map 간 독립성을 가정한다. Seed 반복은 독립 map 수를 늘리지 않는다.',
            'Modeled time은 distance/speed와 기록된 compute의 합이다. 실제 robot wall-clock 측정이 아니다.',
            'Inference는 planning에 포함되므로 planning+adaptation을 compute로 집계하고 inference를 다시 더하지 않는다.',
            '기록되지 않은 terminal planning attempt의 시간은 trace에서 복원할 수 없다. 공유 CPU/GPU 부하와 cold start가 timing에 영향을 줄 수 있다.',
            '병렬 worker의 timing은 concurrent throughput 실행 조건이다. 단독 GPU에서의 latency benchmark나 실시간 robot 지연 보장이 아니다.',
            'DARE는 기존 checkpoint weights와 공통 safety harness의 조합이다. 원 논문의 전체 evaluation protocol 재현으로 표시하지 않는다.',
            'cf_upper는 geometric visibility upper bound를 사용하며 cf_executed/interval/pairwise는 각 학습 방식의 frozen reward predictor를 사용한다. 새로운 online adaptation을 수행했다고 해석하지 않는다.',
            'Belief risk proxy는 collision probability가 아니다. Collision/failure counts는 별도로 보고한다.',
            '서로 다른 rollout의 같은 step 번호는 같은 belief를 뜻하지 않는다. Logged controller changes와 전체 path equality만 구분해 보고한다.',
            '단일 비교의 유의성이나 수치상 1위만으로 모든 baseline 우위, 신규성 또는 연구 목표 달성을 선언하지 않는다.'])


def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def make_plot(output,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    names=report['expected_configs'];x=np.arange(len(names))
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for ax,key,title,unit in zip(axes.flat,
        ('distance95','time95','success95','redundant_distance','inference_mean_ms','logged_compute_seconds'),
        ('95% coverage 도달 거리 · 성공 조건부','95% coverage 도달 modeled time · 성공 조건부','전체 episode 성공률',
         '전체 episode 중복 이동 거리','Decision inference latency','기록된 planning + adaptation'),('m','s','fraction','m','ms','s')):
        for i,name in enumerate(names):
            item=report['algorithms'][name]['metrics'][key]
            if item['mean'] is None:continue
            ax.bar(i,item['mean'],color='#008c79' if name==report['candidate'] else '#417ca5',alpha=.8)
            if item['ci95'] is not None:ax.vlines(i,*item['ci95'],color='#222',linewidth=1.5)
        ax.set_xticks(x,names,rotation=25,ha='right',fontsize=8);ax.set_title(title,fontproperties=font)
        ax.set_ylabel(unit);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f"Closed-loop 95% coverage 비교 · {len(report['maps'])} maps × {len(report['seeds'])} seeds\n오차선: map cluster bootstrap 95% CI",fontproperties=font)
    fig.savefig(output/'comparison95.png',dpi=160);plt.close(fig)


def fmt(value,digits=3):return '해당 없음' if value is None else f'{value:.{digits}f}'


def write_report(output,report):
    output=Path(output)
    targets=('assessment.json','episodes95.csv','summary95.csv','paired_comparisons.csv','paired_episodes.csv','comparison95.png','README.md')
    for name in targets:
        if (output/name).exists():raise FileExistsError(output/name)
    output.mkdir(parents=True,exist_ok=True)
    summary=[];paired=[];pairdetails=[]
    for name,a in report['algorithms'].items():
        summary.append(dict(algorithm=name,episodes=a['episodes'],successes=a['successes'],
            **{k:a['metrics'][k]['mean'] for k in METRICS},collisions=a['collision_count'],
            planning_failures=a['planning_failures'],fallbacks=a['fallbacks']))
        for reference,c in report['comparisons'][name].items():
            row=dict(algorithm=name,reference=reference,paired_episodes=c['paired_episodes'],joint_success_episodes=c['joint_success_episodes'],
                equal_executed_paths=c['equal_executed_paths'],ratio_of_mean_distance_reduction_pct=c['ratio_of_mean_distances_reduction_pct'])
            for metric,v in c['metrics'].items():
                row[metric]=v['mean'];row[metric+'_ci95_low']=v['ci95'][0] if v['ci95'] else None;row[metric+'_ci95_high']=v['ci95'][1] if v['ci95'] else None
            paired.append(row);pairdetails.extend(dict(algorithm=name,reference=reference,**r) for r in c['rows'])
    write_csv(output/'episodes95.csv',report['episodes']);write_csv(output/'summary95.csv',summary)
    if paired:write_csv(output/'paired_comparisons.csv',paired);write_csv(output/'paired_episodes.csv',pairdetails)
    make_plot(output,report)
    lines=['# Closed-loop 95% coverage 비교','',f"원본 sweep: `{report['source']}`",'',
        f"{len(report['maps'])} maps × {len(report['seeds'])} seeds × {len(report['expected_configs'])} configs의 명시한 design을 검증했습니다. 모든 raw summary와 trace의 hash는 `assessment.json`에 기록했습니다.",
        '', '| Algorithm | 성공/전체 | Distance95 (m) | Time95 (s) | 전체 distance (m) | Efficiency (m²/m) | Collisions | Planning failures |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['algorithm']} | {r['successes']}/{r['episodes']} | {fmt(r['distance95'])} | {fmt(r['time95'])} | {fmt(r['distance'])} | {fmt(r['efficiency'])} | {r['collisions']} | {r['planning_failures']} |")
    lines+=['','Distance95와 Time95 평균은 성공 episode만 사용합니다. 전체 distance는 실패를 포함하므로 단독으로 순위를 정하지 않습니다.',
        '', '![95% coverage 비교](comparison95.png)','', '| Algorithm | Inference (ms/decision) | Planning (s/episode) | Adaptation (s/episode) | Fallbacks |',
        '|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['algorithm']} | {fmt(r['inference_mean_ms'])} | {fmt(r['planning_seconds'])} | {fmt(r['adaptation_seconds'])} | {r['fallbacks']} |")
    if report['candidate']:
        lines+=['',f"## {report['candidate']}의 paired 비교",'',
            '| Reference | 공동 성공/전체 pairs | 거리 감소 평균 (%) | 95% map CI (%) | 성공률 차이 | 동일 실행 path |',
            '|---|---:|---:|---|---:|---:|']
        for ref,c in report['comparisons'][report['candidate']].items():
            v=c['metrics']['distance95_reduction_pct'];ci=v['ci95']
            lines.append(f"| {ref} | {c['joint_success_episodes']}/{c['paired_episodes']} | {fmt(v['mean'])} | {fmt(ci[0])+' ~ '+fmt(ci[1]) if ci else '산출 불가'} | {fmt(c['metrics']['success_difference']['mean'])} | {c['equal_executed_paths']} |")
        lines+=['','거리 감소는 `mean(100 × (1 − candidate_distance95/reference_distance95))`이며 CSV의 ratio-of-means와 구분합니다. 실패를 제외해 생기는 선택 편향 때문에 성공률 차이와 함께 읽어야 합니다.']
    lines+=['','## 범위와 한계','']+['- '+text for text in report['limitations']]
    lines+=['','Config별 후보 수·horizon·adaptation 및 checkpoint 경로는 `assessment.json`에 보존합니다. 동일 candidate 수만으로 동일 compute budget을 주장하지 않습니다.',
        'Controller가 기록한 숫자형 `cf_*`, `counterfactual_*`, `predictor_*` diagnostics는 원래 의미를 유지한 key별 집계로 저장합니다. 별도 명시 없이 선택 변화가 개선을 뜻한다고 해석하지 않습니다.','']
    predicted=[(name,d['executed_scan_prediction']) for name,d in report['controller_diagnostics'].items() if 'executed_scan_prediction' in d]
    if predicted:
        lines+=['## 실행 edge의 gain prediction','',
            '| Algorithm | Prediction/실행 steps | Fallback 제외 | RMSE (m²) | MAE (m²) | Bias (m²) |',
            '|---|---:|---:|---:|---:|---:|']
        for name,d in predicted:
            lines.append(f"| {name} | {d['scored_executed_steps']}/{d['steps']} | {d['excluded_fallback_steps']} | {fmt(d['rmse_m2'])} | {fmt(d['mae_m2'])} | {fmt(d['bias_m2'])} |")
        lines+=['','각 policy가 실제로 실행한 edge의 observed gain과 비교한 on-policy error입니다. 서로 다른 policy가 방문한 belief가 다르므로 이 표는 동일 test bank의 predictor 정확도 순위가 아닙니다.','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    report['artifact_sha256']={name:sha(output/name) for name in targets if name!='assessment.json' and (output/name).exists()}
    with (output/'assessment.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def self_test():
    """Synthetic summaries는 도구 검증 전용이며 실험 결과에 포함하지 않는다."""
    with tempfile.TemporaryDirectory() as temp:
        source=Path(temp);(source/'experiment.json').write_text('{}',encoding='utf-8')
        for name,length in [('reference',2.),('candidate',1.)]:
            folder=source/name;folder.mkdir();config=dict(coverage_target=.95,max_steps=2,radius=.2,speed=1.,max_frontiers=48)
            (folder/'config.json').write_text(json.dumps(config),encoding='utf-8')
            (folder/'metadata.json').write_text(json.dumps(dict(seeds=[7])),encoding='utf-8');summaries=[]
            for m in (0,1):
                row=dict(step=0,location_before=[0.,0.],executed_target=[length,0.],distance=length,
                    redundant_distance=0.,coverage=.96,gain=1.,time=length+.3,inference_seconds=.1,planning_seconds=.2)
                summary=dict(map_index=m,map_file=f'{m}.png',seed=7,training_maps=False,steps=1,initial_coverage=.1,
                    success95=True,distance95=length,time95=length+.3,distance=length,modeled_time=length+.3,
                    coverage=.96,efficiency=1/length,planning_failures=0,collision_count=0,fallbacks=0,
                    adaptation_seconds=.1,stop_reason='coverage95')
                summaries.append(summary);(folder/f'trace_{m}_7.json').write_text(json.dumps([row]),encoding='utf-8')
            (folder/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in summaries),encoding='utf-8')
        report=assess(source,['reference','candidate'],[0,1],[7],candidate='candidate')
        require(close(report['comparisons']['candidate']['reference']['metrics']['distance95_reduction_pct']['mean'],50),'Fixture paired metric failed')
        require(close(report['algorithms']['candidate']['metrics']['logged_compute_seconds']['mean'],.3),'Inference double counting')
        target=source/'candidate'/'episodes.jsonl';target.write_text(target.read_text(encoding='utf-8').splitlines()[0]+'\n',encoding='utf-8')
        try:assess(source,['reference','candidate'],[0,1],[7])
        except ValueError:pass
        else:raise AssertionError('Missing declared episode was accepted')
    row=dict(cf_predicted_gain=4.,cf_gain_upper=8.,cf_selected_edge=[1.,0.],executed_target=[1.,0.],gain=2.)
    d=diagnostic_summary([[row]])['executed_scan_prediction'];require(close(d['rmse_m2'],2.),'Executed gain error mismatch')
    row['executed_target']=[2.,0.]
    try:diagnostic_summary([[row]])
    except ValueError:pass
    else:raise AssertionError('Mismatched predicted/executed action was accepted')
    print('5 synthetic checks passed: pairing, compute accounting, incomplete-grid rejection, executed gain error, action consistency')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',type=Path);parser.add_argument('--configs',nargs='+')
    parser.add_argument('--maps',type=int,nargs='+');parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--references',nargs='+');parser.add_argument('--candidate')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent);parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if not all((args.sweep,args.configs,args.maps,args.seeds)):parser.error('--sweep/--configs/--maps/--seeds are required')
    report=assess(args.sweep,args.configs,args.maps,args.seeds,args.references,args.candidate)
    write_report(args.output,report)
    print(json.dumps(dict(output=str(args.output),episodes=len(report['episodes']),configs=report['expected_configs'])))


if __name__=='__main__':main()
