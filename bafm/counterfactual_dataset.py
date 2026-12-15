"""저장 trajectory에서 edge-only 관측 feedback 학습 dataset을 구성한다.

입력은 historical partial occupancy map뿐이다. 실행 target으로 bank를 보충하지
않으며, lag 종료 observation은 interval label에만 사용한다. Oracle은 완성된
label의 별도 평가 파일로 분리한다. 기존 3개 development map의 integration용이다.
"""
import argparse
from collections import OrderedDict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from bafm.audit_maps import read_map, variants, digest
from bafm.belief import build_belief, edge_key
from bafm.counterfactual import RayCache, plan_bounds
from bafm.counterfactual_replay import construct_audit_bank, _oracle_gains_eval_only
from bafm.paths import PROJECT_ROOT, project_path, validate_output
from bafm.runner import seed_all
from classes.agent.agent import Agent
from classes.agent.node_manager import NodeManager
from classes.env.env import Env
from classes.utils import get_cell_position_from_coords
from parameter import FREE


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def _same(actual, expected, message, atol=1e-7):
    if not math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=1e-9):
        raise ValueError(message)


def _freeze_snapshot(belief, location, info, visits, cfg, candidates, cache, sensor_range):
    """실행 target 또는 ground truth를 받지 않는 historical 입력 구성 단계."""
    from bafm.counterfactual_predictor import extract_inputs
    plans = construct_audit_bank(belief, location, info, visits, cfg, candidates, 'edge')
    if not plans:
        return None
    if any(len(p['cells']) != 1 for p in plans):
        raise ValueError('Edge-only bank required for immediate sensor gain')
    historical = info.map.copy()
    cells = [np.asarray(p['cells'], dtype=np.int64) for p in plans]
    prior = plan_bounds(historical, historical, cells, info.cell_size, cache)
    costs = np.asarray([p['utility_cost'] for p in plans], dtype=np.float64)
    robot_cell = get_cell_position_from_coords(location, info, check_negative=False)
    patches, scalars = extract_inputs(historical, np.asarray(cells)[:, 0], robot_cell,
                                    info.cell_size, sensor_range, costs, prior)
    return dict(historical=historical, plans=plans, patches=patches, scalars=scalars,
                costs=costs, prior_bounds=prior, posterior_bounds=prior.copy(),
                feedback_valid=False, start_world=location.copy(),
                cell_size=float(info.cell_size), sensor_range_m=float(sensor_range))


def _match_executed(plans, target):
    matches = [i for i,p in enumerate(plans) if np.array_equal(p['first_edge'], target)]
    if len(matches) > 1:
        raise ValueError('Edge bank has duplicate execution actions')
    return matches[0] if matches else None


def replay_episode(cfg, summary, trace, *, candidates=16, stride=1, lag=4,
                   source_id=0, limit_snapshots=None, oracle=True,
                   output=None, gifs_dir=None, label=None, snapshot_steps=None):
    """모든 source step을 검증하고 선택한 historical snapshot의 입력/label을 반환한다.

lag=4인 terminal sample은 앞선 lag의 부분 label로 바꾸지 않는다. posterior=prior,
feedback_valid=False로 남으며 실제 실행 edge의 immediate gain은 계속 유효하다.
"""
    if min(candidates, stride, lag) < 1:
        raise ValueError('Positive candidates, stride and lag required')
    if len(trace) != summary['steps'] or any(r['step'] != i for i,r in enumerate(trace)):
        raise ValueError('Incomplete/nonsequential source trace')
    if snapshot_steps is not None:
        if (any(type(i) is not int or not 0 <= i < len(trace) for i in snapshot_steps)
                or len(set(snapshot_steps)) != len(snapshot_steps)):
            raise ValueError('Snapshot steps must be unique valid decision indices')
        snapshot_steps=set(snapshot_steps)
    seed_all(summary['seed'])
    env = Env(summary['map_index'], test=not summary['training_maps'])
    manager = NodeManager(); robot = Agent(0, manager, 'cpu')
    robot.update_graph(env.belief_info, env.robot_locations[0].copy())
    denominator = int(np.count_nonzero(env.ground_truth == FREE))
    _same(np.count_nonzero(env.robot_belief == FREE)/denominator,
          summary['initial_coverage'], 'Initial replay coverage mismatch', atol=1e-10)
    radius = round(env.sensor_range/env.cell_size)
    cache = RayCache(env.robot_belief.shape, radius, max_entries=128)
    records, pending, skipped, visits = [], [], [], {}
    example_arrays = None
    attempted = 0; distance = gain_total = 0.
    for step,row in enumerate(trace):
        location = env.robot_locations[0].copy()
        if not np.array_equal(location, row['location_before']):
            raise ValueError(f'Replay location mismatch at step {step}')
        current = None
        selected_step=step in snapshot_steps if snapshot_steps is not None else step % stride == 0
        if selected_step and (limit_snapshots is None or attempted < limit_snapshots):
            attempted += 1
            belief = build_belief(manager, location, env.belief_info, visits,
                                 cfg['max_frontiers'], cfg['radius'], cfg['speed'])
            frozen = _freeze_snapshot(belief, location, env.belief_info, visits, cfg,
                                      candidates, cache, env.sensor_range)
            # Lookup happens only after the observation-only bank has been frozen.
            selected = _match_executed(frozen['plans'], row['executed_target']) if frozen else None
            if selected is None:
                skipped.append(dict(step=step, reason='no_safe_candidates' if frozen is None
                                    else 'executed_edge_absent_from_observation_only_bank',
                                    candidate_count=len(frozen['plans']) if frozen else 0,
                                    executed_target=row['executed_target']))
            else:
                current = dict(source_id=source_id, map_index=summary['map_index'],
                    seed=summary['seed'], step=step, selected=selected,
                    feedback_acquisition_step=step+lag if step+lag<=len(trace) else -1, **frozen)
                records.append(current); pending.append(current)
                if len(records)==1 and output is not None:
                    example_arrays=dict(historical_map=frozen['historical'].astype(np.uint8),
                        observed_map_lag_0=frozen['historical'].astype(np.uint8),
                        bounds_lag_0=frozen['prior_bounds'],costs=frozen['costs'],
                        cell_size=np.asarray(env.cell_size),
                        map_origin_xy=np.asarray([env.belief_origin_x,env.belief_origin_y]),
                        start_world_xy=location.copy())
        before = int(np.count_nonzero(env.robot_belief == FREE))
        target = np.asarray(row['executed_target'], dtype=np.float64)
        distance += float(np.linalg.norm(target-location)); env.step(target, 0)
        after = int(np.count_nonzero(env.robot_belief == FREE))
        gain = float((after-before)*env.cell_size**2); gain_total += gain
        _same(after/denominator, row['coverage'], f'Replay coverage mismatch at step {step}', atol=1e-10)
        _same(gain, row['gain'], f'Replay observed gain mismatch at step {step}')
        _same(distance, row['distance'], f'Replay distance mismatch at step {step}')
        if current is not None:
            current['executed_gain'] = gain
        visits[edge_key(location,target)] = visits.get(edge_key(location,target),0)+1
        robot.update_graph(env.belief_info, target.copy())
        for record in pending:
            if step+1-record['step'] == lag:
                posterior = plan_bounds(record['historical'], env.robot_belief,
                    [np.asarray(p['cells']) for p in record['plans']], env.cell_size, cache)
                prior = record['prior_bounds']
                if (posterior[:,0] < prior[:,0]-1e-7).any() or (posterior[:,1] > prior[:,1]+1e-7).any():
                    raise ValueError('Observation feedback did not contract prior interval')
                record['posterior_bounds'] = posterior
                record['feedback_valid'] = True
                if record is records[0] and example_arrays is not None:
                    example_arrays[f'observed_map_lag_{lag}']=env.robot_belief.astype(np.uint8,copy=True)
                    example_arrays[f'bounds_lag_{lag}']=posterior
        pending = [r for r in pending if step+1-r['step'] < lag]
    if trace:
        _same(trace[-1]['coverage'], summary['coverage'], 'Terminal replay coverage mismatch', atol=1e-10)
    oracle_rows = []
    # All inputs and observed labels are complete before evaluation truth is accessed here.
    oracle_cache = OrderedDict()
    for record in records:
        if record['feedback_valid'] != (record['step']+lag <= len(trace)):
            raise ValueError('Feedback validity and episode censoring disagree')
        if not record['feedback_valid'] and not np.array_equal(record['posterior_bounds'], record['prior_bounds']):
            raise ValueError('Censored posterior must remain equal to the prior')
        chosen = record['selected']; observed = record['executed_gain']
        for name in ('prior_bounds', 'posterior_bounds'):
            low, high = record[name][chosen]
            if not low-1e-7 <= observed <= high+1e-7:
                raise ValueError('Observed executed gain is outside its feedback interval')
        if oracle:
            truth_gain = _oracle_gains_eval_only(env.ground_truth, record['historical'], record['plans'],
                                                env.cell_size, radius, oracle_cache)
            _same(truth_gain[chosen], observed, 'Executed immediate gain and edge oracle differ')
            for name in ('prior_bounds', 'posterior_bounds'):
                if ((truth_gain < record[name][:,0]-1e-7) | (truth_gain > record[name][:,1]+1e-7)).any():
                    raise ValueError('Oracle evaluator containment failed; labels are not repaired')
            oracle_rows.append(truth_gain)
        record.pop('historical')
    report = dict(source_id=source_id, map_index=summary['map_index'], seed=summary['seed'],
        source_mode=summary['mode'], steps_verified=len(trace), coverage_matches=True,
        observed_gain_matches=True, distance_matches=True, actual_observed_gain_m2=gain_total,
        attempted_snapshots=attempted, kept_snapshots=len(records), skipped=skipped,
        requested_snapshot_steps=sorted(snapshot_steps) if snapshot_steps is not None else None,
        feedback_valid=sum(r['feedback_valid'] for r in records),
        feedback_censored=sum(not r['feedback_valid'] for r in records),
        sensor_radius_cells=radius, initial_sensor_radius_cells=env.sensor_range/env.cell_size,
        trajectory_sha256=hashlib.sha256(json.dumps(
            [[r['location_before'],r['executed_target']] for r in trace],
            separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest(),
        trajectory_hash_definition='ordered [location_before,executed_target] only; seed/source excluded',
        execution_label='observed newly FREE area after exactly the recorded next sensor scan')
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        if records:
            from bafm.visualize import save_counterfactual_visuals
            first=records[0]
            _json(output/'example.json',dict(map_index=summary['map_index'],seed=summary['seed'],
                snapshot_step=first['step'],plans=first['plans'],gain_weight=cfg['weights'][0],
                margin=1e-6,plan_kind='edge',feedback_lag=lag))
            with (output/'example.npz').open('xb') as handle:np.savez_compressed(handle,**example_arrays)
            report['visuals']=save_counterfactual_visuals(output,gifs_dir or output.parent/'gifs',
                label or f'source_{source_id}',summary['map_index'],summary['seed'])
        _json(output/'summary.json',report)
    return records, oracle_rows, report


def pack_records(records, candidates=16):
    """padding에는 valid=False를 설정하며 문자열/object/oracle을 저장하지 않는다."""
    if not records:
        raise ValueError('No eligible dataset snapshots')
    b = len(records); d = records[0]['scalars'].shape[-1]
    arrays = dict(patches=np.zeros((b,candidates,3,33,33),np.float32),
        scalars=np.zeros((b,candidates,d),np.float32),
        prior_upper=np.zeros((b,candidates),np.float64),
        prior_bounds=np.zeros((b,candidates,2),np.float64),
        posterior_bounds=np.zeros((b,candidates,2),np.float64),
        costs=np.zeros((b,candidates),np.float64),valid=np.zeros((b,candidates),bool),
        executed_mask=np.zeros((b,candidates),bool),executed_gain=np.zeros((b,candidates),np.float64),
        feedback_valid=np.zeros(b,bool),candidate_cells=np.zeros((b,candidates,2),np.int64),
        candidate_world=np.zeros((b,candidates,2),np.float64))
    for name in ('source_id','map_index','seed','step','feedback_acquisition_step'):
        arrays[name] = np.asarray([r[name] for r in records],dtype=np.int64)
    for i,r in enumerate(records):
        n = len(r['plans'])
        if n > candidates or r['patches'].shape != (n,3,33,33) or r['scalars'].shape != (n,d):
            raise ValueError('Dataset feature shape disagrees with candidate padding')
        for name in ('patches','scalars','prior_bounds','posterior_bounds','costs'):
            arrays[name][i,:n] = r[name]
        arrays['prior_upper'][i,:n] = r['prior_bounds'][:,1]
        arrays['valid'][i,:n] = True; arrays['executed_mask'][i,r['selected']] = True
        arrays['executed_gain'][i,r['selected']] = r['executed_gain']; arrays['feedback_valid'][i] = r['feedback_valid']
        arrays['candidate_cells'][i,:n] = [p['cells'][0] for p in r['plans']]
        arrays['candidate_world'][i,:n] = [p['first_edge'] for p in r['plans']]
    if any(v.dtype.kind not in 'biuf' or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Dataset must contain finite numeric arrays only')
    return arrays


def run(args):
    from bafm.counterfactual_predictor import FEATURE_VERSION, SCALAR_DIM
    sources = [project_path(p).resolve() for p in args.sources]
    out = project_path(args.output).resolve(); validate_output(out)
    if out.exists(): raise FileExistsError(out)
    if len(set(sources)) != len(sources): raise ValueError('Duplicate dataset sources')
    if min(args.candidates,args.stride,args.lag) < 1: raise ValueError('Positive candidates/stride/lag required')
    if args.limit_snapshots is not None and args.limit_snapshots < 1: raise ValueError('Positive snapshot limit required')
    if len(set(args.maps)) != len(args.maps) or len(set(args.seeds)) != len(args.seeds): raise ValueError('Duplicate maps/seeds')
    hashes = {}
    def read(path, lines=False):
        raw = path.read_bytes(); hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        if lines and (not raw or not raw.endswith(b'\n')): raise ValueError('Incomplete source JSONL')
        return [json.loads(line) for line in raw.splitlines()] if lines else json.loads(raw)
    names = sorted(project_path('maps_test').iterdir()); selected=[(m,s) for m in args.maps for s in args.seeds]
    layouts = {}
    for m in args.maps:
        if not 0 <= m < len(names): raise ValueError('Map index outside fixed test split')
        path=names[m]; hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        crop=read_map(path)[2]
        layouts[str(m)] = dict(map_file=path.name,path=str(path),
            layout_sha256=min(digest(v) for v in variants(crop)),file_sha256=hashes[str(path)])
    prepared=[]
    for source in sources:
        cfg=read(source/'config.json');meta=read(source/'metadata.json');rows=read(source/'episodes.jsonl',True)
        summaries={(r['map_index'],r['seed']):r for r in rows}
        if len(summaries)!=len(rows): raise ValueError('Duplicate source episodes')
        if meta['maps'] != [p.name for p in names]: raise ValueError('Source map ordering changed')
        for m,s in selected:
            if (m,s) not in summaries: raise ValueError(f'Missing source episode {(m,s)}')
            r=summaries[m,s]
            if r['training_maps'] or r['map_file']!=names[m].name: raise ValueError('Source map mismatch')
        prepared.append((cfg,meta,summaries))
    gain_weights={float(cfg['weights'][0]) for cfg,_,_ in prepared}
    if len(gain_weights)!=1: raise ValueError('Source gain weights must agree')
    code_paths=('bafm/counterfactual_dataset.py','bafm/counterfactual_predictor.py',
        'bafm/counterfactual_replay.py','bafm/counterfactual.py','bafm/audit_maps.py',
        'bafm/belief.py','classes/env/env.py','classes/env/sensor.py','classes/utils.py',
        'classes/agent/agent.py','classes/agent/node_manager.py','parameter.py')
    code_hashes={str(PROJECT_ROOT/p):hashlib.sha256((PROJECT_ROOT/p).read_bytes()).hexdigest() for p in code_paths}
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    records=[];oracles=[];reports=[]
    try:
        for source_id,(source,(cfg,meta,summaries)) in enumerate(zip(sources,prepared)):
            for m,s in selected:
                trace=read(source/f'trace_{m}_{s}.json')
                kept,truth,report=replay_episode(cfg,summaries[m,s],trace,candidates=args.candidates,
                    stride=args.stride,lag=args.lag,source_id=source_id,
                    limit_snapshots=args.limit_snapshots,oracle=not args.skip_oracle,
                    output=out/'episodes'/f'source_{source_id}_map_{m}_seed_{s}',
                    gifs_dir=out/'gifs',label=f'source_{source_id}_{source.name}')
                records.extend(kept);oracles.extend(truth);reports.append(report)
                report['source_trace_sha256']=hashes[str(source/f'trace_{m}_{s}.json')]
                _json(out/'episodes'/f'source_{source_id}_map_{m}_seed_{s}'/'summary.json',report)
                print(json.dumps(report),flush=True)
        arrays=pack_records(records,args.candidates)
        with (out/'train_data.npz').open('xb') as handle: np.savez_compressed(handle,**arrays)
        if not args.skip_oracle:
            values=np.zeros_like(arrays['prior_upper'])
            for i,truth in enumerate(oracles): values[i,:len(truth)]=truth
            evaluator={k:arrays[k] for k in ('source_id','map_index','seed','step','valid')}
            evaluator['oracle_gain']=values
            with (out/'oracle_eval.npz').open('xb') as handle: np.savez_compressed(handle,**evaluator)
        for path,expected in {**hashes,**code_hashes}.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected: raise ValueError(f'Source changed: {path}')
        split={'train':[0],'validation':[1],'test':[2]}
        split_ok=set(args.maps)=={0,1,2} and len({v['layout_sha256'] for v in layouts.values()})==3
        manifest=dict(complete=True,created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
            purpose='previously inspected development maps; learning integration only, not a final generalization test',
            sources=[dict(source_id=i,path=str(p),mode=prepared[i][0]['mode']) for i,p in enumerate(sources)],
            maps=args.maps,seeds=args.seeds,layouts=layouts,layout_hash_definition='D4 rotation/reflection canonical cropped simulator occupancy; split metadata only',
            suggested_map_split=split if split_ok else None,layout_disjoint_suggested_split=split_ok,
            plan_kind='edge',candidate_bank='deterministic observed-only root-frontier first edges; executed target never appended',
            candidates=args.candidates,stride=args.stride,feedback_lag=args.lag,limit_snapshots=args.limit_snapshots,
            gain_weight=next(iter(gain_weights)),
            feature_version=FEATURE_VERSION,scalar_dimension=SCALAR_DIM,records=len(records),episodes=reports,
            steps_verified=sum(r['steps_verified'] for r in reports),
            skipped_snapshots=sum(len(r['skipped']) for r in reports),
            unique_trajectory_hashes=len({r['trajectory_sha256'] for r in reports}),
            per_map={str(m):dict(episodes=sum(r['map_index']==m for r in reports),
                records=sum(r['kept_snapshots'] for r in reports if r['map_index']==m),
                skipped=sum(len(r['skipped']) for r in reports if r['map_index']==m),
                feedback_valid=sum(r['feedback_valid'] for r in reports if r['map_index']==m)) for m in args.maps},
            oracle_evaluation=not args.skip_oracle,
            array_shapes={k:list(v.shape) for k,v in arrays.items()},source_sha256=hashes,code_sha256=code_hashes,
            files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.npz')},
            elapsed_seconds=time.perf_counter()-started,
            limitations=['실행하지 않은 candidate의 oracle gain은 oracle_eval.npz에만 있으며 training input 또는 label로 사용하지 않는다.',
                'posterior interval은 고정 historical UNKNOWN mask에 대한 area다. 종료 censoring은 feedback_valid=False이며 prior를 그대로 유지한다.',
                'executed_gain은 선택된 edge의 실제 next-scan newly FREE area다. full route 또는 미래 return의 label이 아니다.',
                'train_data의 candidate별 공간 정보는 historical map에서만 계산된다. layout hash는 split 검증 전용이다.',
                'source와 seed가 달라도 동일 map 및 유사 trajectory가 반복되므로 sample을 독립 episode로 간주하지 않는다.'])
        _json(out/'manifest.json',manifest)
    except BaseException as error:
        _json(out/'FAILED.json',dict(error=repr(error),completed_episodes=len(reports)))
        raise
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--maps',type=int,nargs='+',default=[0,1,2]);parser.add_argument('--seeds',type=int,nargs='+',default=[7,11])
    parser.add_argument('--stride',type=int,default=1);parser.add_argument('--lag',type=int,default=4)
    parser.add_argument('--candidates',type=int,default=16);parser.add_argument('--limit-snapshots',type=int)
    parser.add_argument('--skip-oracle',action='store_true',help='별도 evaluator oracle 파일 생성을 생략한다')
    run(parser.parse_args())


if __name__=='__main__':main()
