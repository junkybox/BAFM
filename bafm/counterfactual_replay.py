"""실제 저장 trajectory에서 고정 audit route의 counterfactual gain bound를 검증한다.

새 policy rollout이나 training이 아니다. historical belief에서 구성한 route와
UNKNOWN mask를 고정하고, 실제 이후 observation만으로 bounds를 갱신한다.
ground truth는 별도 oracle 및 replay coverage 검사에서만 사용한다.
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
from scipy.ndimage import distance_transform_edt

from bafm.belief import build_belief, edge_key, segment_safe
from bafm.counterfactual import RayCache, plan_bounds, utility_preferences
from bafm.paths import project_path, validate_output, PROJECT_ROOT
from bafm.runner import seed_all
from classes.agent.agent import Agent
from classes.agent.node_manager import NodeManager
from classes.env.env import Env
from classes.env.sensor import sensor_work
from classes.utils import get_cell_position_from_coords
from parameter import FREE, UNKNOWN


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def construct_audit_bank(belief, location, info, visits, cfg, count=16, kind='route'):
    """known-free root→frontier route만 사용하며 Env/ground truth를 받지 않는다.

    first-edge별 가장 짧은 route를 먼저 선택하고 나머지는 route distance 순으로
    채운다. 이는 historical Flow candidate bank가 아닌 새 deterministic auditbank다.
    """
    if count < 1 or kind not in ('route', 'edge'):
        raise ValueError('Invalid audit candidate count or plan kind')
    clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1]*info.cell_size
    bank, seen = [], set()
    weights = np.asarray(cfg['weights'], dtype=np.float64)
    for index, original in enumerate(belief.paths):
        path = [np.asarray(p, dtype=np.float64) for p in original]
        if not path or not all(segment_safe(a, b, info, cfg['radius'], clearance)
                for a, b in zip([location]+path[:-1], path)):
            continue
        plan = path if kind == 'route' else path[:1]
        cells = get_cell_position_from_coords(np.asarray(plan), info, check_negative=False).reshape(-1, 2)
        identity = tuple(map(tuple, cells.tolist()))
        if identity in seen:
            continue
        seen.add(identity)
        length = sum(float(np.linalg.norm(b-a)) for a, b in zip([location]+plan[:-1], plan))
        risk = sum(1./(1.+clearance[y, x]) for x, y in cells)
        revisited = sum(float(np.linalg.norm(b-a)) for a, b in zip([location]+plan[:-1], plan)
                        if visits.get(edge_key(a, b), 0))
        costs = [length, length/cfg['speed'], float(risk), revisited]
        bank.append(dict(frontier_index=index, frontier_world=np.asarray(belief.coords[index]).tolist(),
            world=np.asarray(plan).tolist(), cells=cells.tolist(), first_edge=plan[0].tolist(),
            distance_m=length, modeled_travel_seconds=costs[1], risk_sum=costs[2],
            historical_revisit_distance_m=revisited, utility_cost=float(weights[1:] @ costs)))
    bank.sort(key=lambda p:(p['distance_m'], tuple(p['first_edge']), tuple(p['frontier_world'])))
    representatives, remainder, groups = [], [], set()
    for plan in bank:
        key = tuple(plan['first_edge'])
        (remainder if key in groups else representatives).append(plan)
        groups.add(key)
    return (representatives+remainder)[:count]


def _oracle_gains_eval_only(truth, historical, plans, cell_size, radius_cells, pose_cache):
    """original sensor_work의 독립 evaluator; 반환값은 bounds/선택의 입력이 아니다."""
    gains = []
    for plan in plans:
        union = np.zeros(truth.shape, dtype=bool)
        for x, y in plan['cells']:
            key = (int(x), int(y))
            if key not in pose_cache:
                view = np.full(truth.shape, UNKNOWN, dtype=np.uint8)
                sensor_work(np.asarray(key), radius_cells, view, truth)
                pose_cache[key] = view == FREE
                if len(pose_cache) > 128:
                    pose_cache.popitem(last=False)
            else:
                pose_cache.move_to_end(key)
            union |= pose_cache[key]
        gains.append(float(np.count_nonzero(union & (historical == UNKNOWN))*cell_size**2))
    return np.asarray(gains, dtype=np.float64)


def _measure(snapshot, observed, lag, cache, gain_weight, margin, observed_gain, bounds=None,bounds_seconds=None):
    cells = [np.asarray(p['cells']) for p in snapshot['plans']]
    if bounds is None:
        started=time.perf_counter()
        bounds = plan_bounds(snapshot['historical'], observed, cells, snapshot['cell_size'], cache)
        bounds_seconds=time.perf_counter()-started
    oracle = snapshot['oracle_gains']
    if not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]+1e-8).any():
        raise ValueError('Invalid gain bounds')
    if (oracle < bounds[:, 0]-1e-7).any() or (oracle > bounds[:, 1]+1e-7).any():
        raise ValueError(f'Oracle containment failed at snapshot={snapshot["step"]}, lag={lag}')
    previous = snapshot['records'][-1] if snapshot['records'] else None
    if previous:
        old = np.asarray(previous['bounds_m2'])
        if (bounds[:, 0] < old[:, 0]-1e-7).any() or (bounds[:, 1] > old[:, 1]+1e-7).any():
            raise ValueError('Monotone observation did not contract the interval')
    costs = np.array([p['utility_cost'] for p in snapshot['plans']])
    preferences = utility_preferences(bounds, costs, gain_weight, margin)
    pairs = {tuple(map(int, p)) for p in np.argwhere(preferences)}
    old_pairs = set(map(tuple, previous['certified_pairs'])) if previous else set()
    if not old_pairs <= pairs:
        raise ValueError('A previously certified preference disappeared')
    initial_pairs = set(map(tuple, snapshot['records'][0]['certified_pairs'])) if snapshot['records'] else pairs
    distinct = {pair for pair in pairs if snapshot['plans'][pair[0]]['first_edge'] != snapshot['plans'][pair[1]]['first_edge']}
    gains_only = {tuple(map(int,p)) for p in np.argwhere(utility_preferences(bounds,np.zeros(len(costs)),gain_weight,margin))}
    initial_gain_pairs = set(map(tuple,snapshot['records'][0]['gain_only_certified_pairs'])) if snapshot['records'] else gains_only
    lower,upper=gain_weight*bounds[:,0]-costs,gain_weight*bounds[:,1]-costs
    possible=upper >= lower.max()-1e-10
    initial_possible=np.asarray(snapshot['records'][0]['potentially_optimal_mask']) if snapshot['records'] else possible
    new_competitive={p for p in distinct-initial_pairs if initial_possible[p[0]] and initial_possible[p[1]]}
    distinct_opportunities=sum(snapshot['plans'][i]['first_edge'] != snapshot['plans'][j]['first_edge']
                               for i in range(len(costs)) for j in range(i+1,len(costs)))
    competitive_opportunities=sum(initial_possible[i] and initial_possible[j] and
        snapshot['plans'][i]['first_edge'] != snapshot['plans'][j]['first_edge']
        for i in range(len(costs)) for j in range(i+1,len(costs)))
    oracle_utilities = gain_weight*oracle-costs
    if any(not oracle_utilities[i] > oracle_utilities[j]+margin-1e-8 for i,j in pairs):
        raise ValueError('Certified utility preference contradicts evaluator oracle')
    widths = bounds[:, 1]-bounds[:, 0]
    return dict(lag=lag, observed_after_decisions=snapshot['step']+lag,
        previous_checked_lag=previous['lag'] if previous else None,
        bounds_only_seconds=float(bounds_seconds or 0.),
        bounds_m2=bounds.tolist(), width_mean_m2=float(widths.mean()), width_max_m2=float(widths.max()),
        certified_pairs=[list(p) for p in sorted(pairs)],
        new_pairs_since_previous=[list(p) for p in sorted(pairs-old_pairs)] if previous else [],
        new_pairs_since_initial=[list(p) for p in sorted(pairs-initial_pairs)],
        different_first_edge_pairs=[list(p) for p in sorted(distinct)],
        new_different_first_edge_pairs_since_initial=[list(p) for p in sorted(distinct-initial_pairs)],
        gain_only_certified_pairs=[list(p) for p in sorted(gains_only)],
        new_gain_only_pairs_since_initial=[list(p) for p in sorted(gains_only-initial_gain_pairs)],
        potentially_optimal_mask=possible.tolist(),
        newly_eliminated_initial_candidates=np.flatnonzero(initial_possible & ~possible).tolist(),
        new_initially_competitive_different_edge_pairs=[list(p) for p in sorted(new_competitive)],
        unordered_pair_opportunities=len(costs)*(len(costs)-1)//2,
        different_first_edge_pair_opportunities=distinct_opportunities,
        initially_competitive_different_edge_pair_opportunities=int(competitive_opportunities),
        actual_trajectory_observed_gain_since_snapshot_m2=observed_gain,
        oracle_containment=True, bounds_contracted=True, certified_oracle_consistent=True)


def summarize_snapshots(snapshots, lags):
    result = {}
    for lag in [0]+list(lags):
        available = [(s, next((r for r in s['records'] if r['lag'] == lag), None)) for s in snapshots]
        rows = [(s,r) for s,r in available if r is not None]
        result[str(lag)] = dict(snapshots=len(rows), censored_snapshots=len(available)-len(rows),
            candidates=sum(len(s['plans']) for s,r in rows),
            mean_width_m2=float(np.mean([r['width_mean_m2'] for s,r in rows])) if rows else None,
            mean_initial_width_m2=float(np.mean([s['records'][0]['width_mean_m2'] for s,r in rows])) if rows else None,
            bounds_only_seconds_total=sum(r['bounds_only_seconds'] for s,r in rows),
            bounds_only_seconds_mean=float(np.mean([r['bounds_only_seconds'] for s,r in rows])) if rows else None,
            certified_pairs=sum(len(r['certified_pairs']) for s,r in rows),
            new_pairs_since_initial=sum(len(r['new_pairs_since_initial']) for s,r in rows),
            different_first_edge_pairs=sum(len(r['different_first_edge_pairs']) for s,r in rows),
            new_different_first_edge_pairs_since_initial=sum(len(r['new_different_first_edge_pairs_since_initial']) for s,r in rows),
            gain_only_certified_pairs=sum(len(r['gain_only_certified_pairs']) for s,r in rows),
            new_gain_only_pairs_since_initial=sum(len(r['new_gain_only_pairs_since_initial']) for s,r in rows),
            new_initially_competitive_different_edge_pairs=sum(len(r['new_initially_competitive_different_edge_pairs']) for s,r in rows),
            newly_eliminated_initial_candidates=sum(len(r['newly_eliminated_initial_candidates']) for s,r in rows),
            unordered_pair_opportunities=sum(r['unordered_pair_opportunities'] for s,r in rows),
            different_first_edge_pair_opportunities=sum(r['different_first_edge_pair_opportunities'] for s,r in rows),
            initially_competitive_different_edge_pair_opportunities=sum(r['initially_competitive_different_edge_pair_opportunities'] for s,r in rows),
            snapshots_with_new_different_first_edge_pair=sum(bool(r['new_different_first_edge_pairs_since_initial']) for s,r in rows),
            oracle_containment_failures=0, contraction_failures=0)
    return result


def _save_visuals(output,gifs_dir,label,map_index,seed):
    from bafm.visualize import save_counterfactual_visuals
    return save_counterfactual_visuals(output,gifs_dir,label,map_index,seed)


def replay_episode(cfg, summary, trace, output, *, candidates=16, stride=8, lags=(1,4,16),
                   plan_kind='route', limit_snapshots=None, margin=1e-6,gifs_dir=None,label=None):
    """저장된 모든 edge를 replay한다. snapshot 제한은 trajectory 검증을 줄이지 않는다."""
    if len(trace) != summary['steps'] or any(r['step'] != i for i,r in enumerate(trace)):
        raise ValueError('Incomplete/nonsequential source trace')
    seed_all(summary['seed'])
    env = Env(summary['map_index'], test=not summary['training_maps'])
    manager = NodeManager(); robot = Agent(0, manager, 'cpu')
    robot.update_graph(env.belief_info, env.robot_locations[0].copy())
    denominator = int(np.count_nonzero(env.ground_truth == FREE))
    initial = np.count_nonzero(env.robot_belief == FREE)/denominator
    if not math.isclose(initial, summary['initial_coverage'], abs_tol=1e-10, rel_tol=0.):
        raise ValueError('Initial replay belief differs from source')
    radius_cells = round(env.sensor_range/env.cell_size)
    cache = RayCache(env.robot_belief.shape, radius_cells, max_entries=128)
    oracle_cache = OrderedDict()
    snapshots, pending, visits = [], [], {}
    example_arrays = None
    distance = gain_total = 0.
    for step, row in enumerate(trace):
        location = env.robot_locations[0].copy()
        if not np.array_equal(location, row['location_before']):
            raise ValueError(f'Replay location mismatch at step {step}')
        if step % stride == 0 and (limit_snapshots is None or len(snapshots) < limit_snapshots):
            belief = build_belief(manager, location, env.belief_info, visits,
                cfg['max_frontiers'], cfg['radius'], cfg['speed'])
            plans = construct_audit_bank(belief, location, env.belief_info, visits, cfg, candidates, plan_kind)
            if plans:
                historical = env.robot_belief.copy()
                snapshot = dict(step=step, start_world=location.tolist(), cell_size=env.cell_size,
                    map_origin_xy=[env.belief_origin_x,env.belief_origin_y], plans=plans,
                    historical=historical, records=[], gain_at_start=gain_total,
                    unique_first_edges=len({tuple(p['first_edge']) for p in plans}),
                    unique_scan_poses=len({tuple(pose) for p in plans for pose in p['cells']}))
                # Bounds are computed solely from the frozen observed snapshot;
                # the oracle is evaluated afterwards and cannot select candidates.
                bounds_started=time.perf_counter()
                initial_bounds=plan_bounds(historical, historical, [np.asarray(p['cells']) for p in plans], env.cell_size, cache)
                bounds_seconds=time.perf_counter()-bounds_started
                oracle_started=time.perf_counter()
                snapshot['oracle_gains'] = _oracle_gains_eval_only(env.ground_truth, historical, plans,
                    env.cell_size, radius_cells, oracle_cache)
                snapshot['oracle_evaluator_seconds']=time.perf_counter()-oracle_started
                snapshot['records'].append(_measure(snapshot, historical, 0, cache, cfg['weights'][0], margin, 0.,initial_bounds,bounds_seconds))
                snapshots.append(snapshot); pending.append(snapshot)
                if len(snapshots) == 1:
                    example_arrays = dict(historical_map=historical.astype(np.uint8),
                        observed_map_lag_0=historical.astype(np.uint8),
                        bounds_lag_0=np.asarray(snapshot['records'][0]['bounds_m2']),
                        costs=np.asarray([p['utility_cost'] for p in plans]),
                        oracle_gains_eval_only=snapshot['oracle_gains'], cell_size=np.asarray(env.cell_size),
                        map_origin_xy=np.asarray(snapshot['map_origin_xy']), start_world_xy=location)
        before = int(np.count_nonzero(env.robot_belief == FREE))
        target = np.asarray(row['executed_target'], dtype=np.float64)
        distance += float(np.linalg.norm(target-location))
        env.step(target, 0)
        now = int(np.count_nonzero(env.robot_belief == FREE))
        gain = (now-before)*env.cell_size**2; gain_total += gain
        if not math.isclose(now/denominator, row['coverage'], abs_tol=1e-10, rel_tol=0.):
            raise ValueError(f'Replay coverage mismatch at step {step}')
        if not math.isclose(gain, row['gain'], abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError(f'Replay observed gain mismatch at step {step}')
        if not math.isclose(distance, row['distance'], abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError(f'Replay distance mismatch at step {step}')
        visits[edge_key(location,target)] = visits.get(edge_key(location,target),0)+1
        robot.update_graph(env.belief_info, target.copy())
        for snapshot in pending:
            lag = step+1-snapshot['step']
            if lag in lags:
                measurement = _measure(snapshot, env.robot_belief, lag, cache, cfg['weights'][0], margin,
                                       gain_total-snapshot['gain_at_start'])
                snapshot['records'].append(measurement)
                if snapshot is snapshots[0]:
                    example_arrays[f'observed_map_lag_{lag}'] = env.robot_belief.astype(np.uint8, copy=True)
                    example_arrays[f'bounds_lag_{lag}'] = np.asarray(measurement['bounds_m2'])
        pending = [s for s in pending if step+1-s['step'] < max(lags)]
    if trace and not math.isclose(trace[-1]['coverage'], summary['coverage'], abs_tol=1e-10, rel_tol=0.):
        raise ValueError('Summary and terminal trace coverage differ')
    public = []
    for snapshot in snapshots:
        public.append({k:v for k,v in snapshot.items() if k not in ('historical','oracle_gains','gain_at_start')})
        public[-1]['oracle_gain_m2_eval_only'] = snapshot['oracle_gains'].tolist()
        public[-1]['censored_lags'] = [lag for lag in lags if snapshot['step']+lag > len(trace)]
    report = dict(map_index=summary['map_index'], seed=summary['seed'], source_mode=summary['mode'],
        steps_verified=len(trace), coverage_matches=True, observed_gain_matches=True, distance_matches=True,
        actual_observed_gain_m2=gain_total, snapshots=len(public), plan_kind=plan_kind,
        actual_sensor_radius_cells=radius_cells, initial_sensor_radius_cells=env.sensor_range/env.cell_size,
        per_lag=summarize_snapshots(public,lags))
    output.mkdir(parents=True, exist_ok=False)
    _json(output/'audit.json',public); _json(output/'summary.json',report)
    if public:
        _json(output/'example.json',dict(map_index=summary['map_index'],seed=summary['seed'],
            plan_kind=plan_kind,gain_weight=cfg['weights'][0],margin=margin,snapshot_step=public[0]['step'],**public[0]))
        np.savez_compressed(output/'example.npz',**example_arrays)
        report['visuals']=_save_visuals(output,Path(gifs_dir) if gifs_dir else output.parents[1]/'gifs',
            label or summary['mode'],summary['map_index'],summary['seed'])
        _json(output/'summary.json',report)
    return report, public


def run(args):
    source, output = project_path(args.source), project_path(args.output)
    validate_output(output)
    if output.exists():
        raise FileExistsError(output)
    if args.stride < 1 or args.candidates < 1 or not args.lags or any(x < 1 for x in args.lags):
        raise ValueError('Positive stride, candidate count and lags required')
    if len(set(args.lags)) != len(args.lags) or len(set(args.maps)) != len(args.maps) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Duplicate lags/maps/seeds')
    if args.limit_snapshots is not None and args.limit_snapshots < 1:
        raise ValueError('Snapshot limit must be positive')
    if not math.isfinite(args.margin) or args.margin < 0:
        raise ValueError('Preference margin must be finite and nonnegative')
    args.lags = sorted(args.lags)
    hashes = {}
    def read(path, lines=False):
        raw=path.read_bytes();hashes[str(path)]=hashlib.sha256(raw).hexdigest()
        if lines and (not raw or not raw.endswith(b'\n')):raise ValueError(f'Incomplete JSONL: {path}')
        return [json.loads(line) for line in raw.splitlines()] if lines else json.loads(raw)
    cfg = read(source/'config.json'); metadata = read(source/'metadata.json')
    rows = read(source/'episodes.jsonl',lines=True)
    summaries = {(r['map_index'],r['seed']):r for r in rows}
    if len(summaries) != len(rows):raise ValueError('Duplicate source episodes')
    map_names = sorted(p.name for p in project_path('maps_test').iterdir())
    if metadata['maps'] != map_names:raise ValueError('Source map ordering changed')
    selected = [(m,s) for m in args.maps for s in args.seeds]
    for pair in selected:
        if pair not in summaries:raise ValueError(f'Missing source episode {pair}')
        row = summaries[pair]
        if row['training_maps'] or row['map_file'] != map_names[pair[0]%len(map_names)]:
            raise ValueError('Expected matching fixed-start test-map episodes')
        map_file = project_path('maps_test')/row['map_file']
        hashes[str(map_file)] = hashlib.sha256(map_file.read_bytes()).hexdigest()
    output.mkdir(parents=True,exist_ok=False)
    code_hashes={str(PROJECT_ROOT/p):hashlib.sha256((PROJECT_ROOT/p).read_bytes()).hexdigest() for p in
        ('bafm/counterfactual_replay.py','bafm/counterfactual.py','bafm/belief.py','classes/env/env.py',
         'classes/env/sensor.py','classes/utils.py','classes/agent/agent.py','classes/agent/node_manager.py','parameter.py')}
    protocol=dict(source=str(source), created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        policy_generation=False, training=False, plan_kind=args.plan_kind,
        candidate_bank='deterministic_reconstructed_audit_bank; not the original Flow candidate bank',
        maps=args.maps,seeds=args.seeds,candidates=args.candidates,stride=args.stride,lags=args.lags,
        limit_snapshots=args.limit_snapshots,margin=args.margin,gain_weight=cfg['weights'][0],
        costs='fixed historical route: weighted distance + distance/speed + sum endpoint clearance risk + already-visited edge length',
        scans='route waypoints only; root scan excluded; edge mode uses only first waypoint',
        config=cfg, source_metadata=metadata,code_sha256=code_hashes,
        limitations=['oracle_gain_m2_eval_only는 evaluator 전용이며 candidate construction, bounds 또는 preference label의 입력으로 사용하지 않는다.',
          'original H4 Flow bank를 재생성하지 않는다. root→frontier route이며 inter-frontier route를 이어 붙이지 않는다.',
          'lag는 historical decision t 이후 실제로 실행된 edge 수다. t+lag가 source 종료를 넘으면 censored로 기록한다.',
          'pair와 snapshot은 서로 correlated되어 있으므로 독립 표본 confidence나 성능 향상으로 해석하지 않는다.',
          'bounds_only_seconds는 plan_bounds 호출 시간이다. 전체 elapsed time은 graph 재구성, sensor replay, oracle 및 GIF rendering을 포함하므로 policy inference 시간으로 해석하지 않는다.',
          'potentially optimal은 upper utility >= 현재 최대 lower utility이다. 유용성은 초기 후보 둘 다 competitive이고 first edge가 다른 새 preference와 별도로 보고한다.',
          'strict winner/loser pair의 기회 수는 unordered N(N-1)/2로 집계한다. 같은 snapshot의 서로 다른 lag에 같은 pair가 반복될 수 있다.',
          'region/cost별 candidate 선택 및 historical UNKNOWN mask를 고정한다. 이후 관측으로 과거 candidate를 재선택하지 않는다.'])
    _json(output/'metadata.json',protocol)
    all_reports, all_snapshots = [], []
    start=time.perf_counter()
    try:
        with (output/'audit.jsonl').open('x',encoding='utf-8') as stream:
            for m, seed in selected:
                trace=read(source/f'trace_{m}_{seed}.json')
                report,snapshots=replay_episode(cfg,summaries[m,seed],trace,
                    output/'episodes'/f'map_{m}_seed_{seed}',candidates=args.candidates,stride=args.stride,
                    lags=args.lags,plan_kind=args.plan_kind,limit_snapshots=args.limit_snapshots,margin=args.margin,
                    gifs_dir=project_path(args.gifs_dir) if args.gifs_dir else output/'gifs',label=source.name)
                all_reports.append(report);all_snapshots.extend(dict(map_index=m,seed=seed,**s) for s in snapshots)
                for snapshot in snapshots:
                    stream.write(json.dumps(dict(map_index=m,seed=seed,**snapshot),ensure_ascii=False,allow_nan=False)+'\n')
                stream.flush();print(json.dumps(report),flush=True)
        for path,digest in hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError(f'Source changed: {path}')
        for path,digest in code_hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError(f'Audit source code changed: {path}')
        result=dict(complete=True,source=str(source),episodes=len(all_reports),snapshots=len(all_snapshots),
            steps_verified=sum(r['steps_verified'] for r in all_reports),per_episode=all_reports,
            per_lag=summarize_snapshots(all_snapshots,args.lags),
            per_map={str(m):dict(episodes=sum(r['map_index']==m for r in all_reports),
                per_lag=summarize_snapshots([s for s in all_snapshots if s['map_index']==m],args.lags)) for m in args.maps},
            elapsed_seconds=time.perf_counter()-start,source_sha256=hashes,code_sha256=code_hashes)
        _json(output/'summary.json',result)
    except BaseException as error:
        _json(output/'FAILED.json',dict(error=repr(error),completed_episodes=len(all_reports),source_sha256=hashes))
        raise
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,help='기존 config별 evaluation directory')
    parser.add_argument('--output',required=True)
    parser.add_argument('--maps',type=int,nargs='+',default=[0,1,2]);parser.add_argument('--seeds',type=int,nargs='+',default=[7,11])
    parser.add_argument('--plan-kind',choices=['route','edge'],default='route')
    parser.add_argument('--candidates',type=int,default=16);parser.add_argument('--stride',type=int,default=8)
    parser.add_argument('--lags',type=int,nargs='+',default=[1,4,16]);parser.add_argument('--limit-snapshots',type=int)
    parser.add_argument('--margin',type=float,default=1e-6)
    parser.add_argument('--gifs-dir',help='모든 source의 GIF를 함께 저장할 directory; 기본 output/gifs')
    run(parser.parse_args())


if __name__=='__main__':main()
