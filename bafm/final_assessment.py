"""Strict retrospective assessment of a completed matched exploration sweep.

No simulation, model updates, or source-result mutation occurs. Provide explicit
--configs/--maps/--seeds to audit the intended design, including experiments
missing the same episode from every algorithm. Otherwise the completed sweep's
report and observed Cartesian map/seed grid define the expected design.
"""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from bafm.milestone95_report import at95, estimate, aggregate, write_csv, METRICS
from bafm.paths import project_path, validate_output


def read_json(path, hashes):
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def read_rows(path, hashes):
    raw = path.read_bytes()
    if not raw or not raw.endswith(b'\n'):
        raise ValueError(f'Empty or incomplete JSONL write: {path}')
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(line) for line in raw.splitlines()]


def validate_pairs(data, expected_pairs=None):
    """Reject duplicate/missing pairs, map-file conflicts and differing starts."""
    if not data:
        raise ValueError('No algorithm episodes')
    reference = None
    for name, rows in data.items():
        pairs = [(r['map_index'], r['seed']) for r in rows]
        if len(pairs) != len(set(pairs)) or not pairs:
            raise ValueError(f'Duplicate or empty episodes for {name}')
        grid = {(m, s) for m in {k[0] for k in pairs} for s in {k[1] for k in pairs}}
        if set(pairs) != grid or expected_pairs is not None and set(pairs) != set(expected_pairs):
            raise ValueError(f'Missing or unexpected map/seed pairs for {name}')
        protocol = {key: (r.get('map_file'), r['initial_coverage'], r['training_maps'])
                    for key, r in zip(pairs, rows)}
        if reference is not None and protocol != reference:
            raise ValueError(f'Mismatched paired episode identities or initial beliefs for {name}')
        reference = protocol
    return sorted(reference)


def validate_trace(summary, trace):
    if len(trace) != summary['steps']:
        raise ValueError('Incomplete trace length')
    for i, row in enumerate(trace):
        if row['step'] != i:
            raise ValueError('Nonsequential trace steps')
        if i and not np.allclose(row['location_before'], trace[i-1]['executed_target'], atol=1e-8):
            raise ValueError('Discontinuous trace')
    if trace:
        for key, source_key in [('coverage', 'coverage'), ('distance', 'distance'), ('time', 'modeled_time')]:
            if not math.isclose(trace[-1][key], summary[source_key], rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f'Trace and summary disagree: {key}')
    return at95(summary, trace)


def paired_report(rows, reference_rows, paths, reference_paths):
    reference = {(r['map_index'], r['seed']): r for r in reference_rows}
    paired = []
    for r in rows:
        key = r['map_index'], r['seed']
        b = reference[key]
        valid = r['success95'] and b['success95'] and b['distance95'] > 0
        paired.append(dict(map_index=r['map_index'], seed=r['seed'],
                           distance_difference_m=r['distance95']-b['distance95'] if valid else None,
                           relative_distance_reduction_pct=100*(1-r['distance95']/b['distance95']) if valid else None,
                           time_difference_s=r['time95']-b['time95'] if valid else None,
                           success_difference=int(r['success95'])-int(b['success95']),
                           equal_executed_path=paths[key]==reference_paths[key]))
    return dict(paired_episodes=len(paired), equal_executed_paths=sum(r['equal_executed_path'] for r in paired),
                distance_difference_m=estimate(paired, 'distance_difference_m'),
                relative_distance_reduction_pct=estimate(paired, 'relative_distance_reduction_pct'),
                time_difference_s=estimate(paired, 'time_difference_s'),
                success_difference=estimate(paired, 'success_difference'))


def assess(source, expected_configs=None, maps=None, seeds=None):
    source = project_path(source)
    hashes = {}
    completed = read_json(source/'report.json', hashes)
    experiment = read_json(source/'experiment.json', hashes)
    declared = [Path(name).name for name in completed['runs']]
    if len(declared) != len(set(declared)):
        raise ValueError('Duplicate algorithm entries in completed report')
    names = expected_configs or declared
    if set(names) != set(declared) or len(names) != len(set(names)):
        raise ValueError('Expected algorithms do not match completed sweep report')
    if (maps is None) != (seeds is None):
        raise ValueError('Provide --maps and --seeds together')
    expected = {(m, s) for m in maps for s in seeds} if maps is not None else None
    raw, data, paths, configs, metadata, gates = {}, {}, {}, {}, {}, {}
    for name in names:
        folder = source/name
        configs[name] = read_json(folder/'config.json', hashes)
        metadata[name] = read_json(folder/'metadata.json', hashes)
        raw[name] = read_rows(folder/'episodes.jsonl', hashes)
    pairs = validate_pairs(raw, expected)
    learned_hashes = {metadata[name].get('checkpoint_sha256') for name in names
                      if configs[name].get('mode') not in ('classical', 'dare')}
    if None in learned_hashes or '' in learned_hashes or len(learned_hashes) > 1:
        raise ValueError('Learned flow policies must have one matching nonempty checkpoint SHA256')
    # DARE, if explicitly included, has its own architecture/checkpoint; retain its hash separately.
    budget = {name: dict(candidates=configs[name]['candidates'],
                        rerank_extra_samples=configs[name].get('rerank_extra_samples', 0),
                        adapt_samples=configs[name].get('adapt_samples'),
                        adapt_steps=configs[name].get('adapt_steps'),
                        adapt_frequency=configs[name].get('adapt_frequency')) for name in names}
    extras = {row['rerank_extra_samples'] for row in budget.values()}
    shared_keys = ('coverage_target', 'max_steps', 'radius', 'speed', 'max_frontiers', 'candidates', 'horizon')
    common = None
    for name in names:
        protocol = {k: configs[name].get(k) for k in shared_keys}
        if common is not None and protocol != common:
            raise ValueError(f'Different evaluation or candidate budgets: {name}')
        common = protocol
        if configs[name]['coverage_target'] < .95:
            raise ValueError('Source must run at least to 95% coverage')
        if set(metadata[name]['seeds']) != {s for _, s in pairs}:
            raise ValueError(f'Metadata seed mismatch: {name}')
        data[name], paths[name] = [], {}
        gate_rows = []
        for summary in raw[name]:
            if summary['coverage_target'] != configs[name]['coverage_target']:
                raise ValueError(f'Summary/config target mismatch: {name}')
            trace = read_json(source/name/f"trace_{summary['map_index']}_{summary['seed']}.json", hashes)
            row = validate_trace(summary, trace)
            if summary['coverage_target'] == .95:
                row.update(collision_count=summary['collision_count'], planning_failures=summary['planning_failures'])
            row['algorithm'] = name
            data[name].append(row)
            prefix = trace[:row['steps']]
            paths[name][summary['map_index'], summary['seed']] = [r['executed_target'] for r in prefix]
            gate_rows.extend(r for r in prefix if 'gate_enabled' in r)
        enabled = [r for r in gate_rows if r['gate_enabled']]
        requested = sum(bool(r['gate_override']) for r in enabled)
        effective = sum(not np.allclose(r['executed_target'], r['gate_reference_edge'], atol=1e-8) for r in enabled)
        gates[name] = dict(logged_decisions=len(gate_rows), enabled_decisions=len(enabled),
                           ready_decisions=sum(bool(r['gate_ready']) for r in enabled),
                           predicted_overrides=requested, executed_reference_deviations=int(effective),
                           blocked_raw_winners=sum(bool(r['gate_blocked_raw_winner']) for r in enabled),
                           rejected_candidates=sum(r['gate_rejected_candidate_count'] for r in enabled),
                           mean_eligible_edges=float(np.mean([r['gate_eligible_edges'] for r in enabled])) if enabled else None)
    # Reject snapshots that changed while the audit was reading them.
    for name, digest in hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source changed during audit: {name}')
    algorithms = {name: aggregate(rows) for name, rows in data.items()}
    references = [n for n in ('classical', 'static', 'rerank', 'online', 'bafm', 'rerank_guarded', 'static_reference') if n in data]
    comparisons = {name: {ref: paired_report(rows, data[ref], paths[name], paths[ref])
                          for ref in references if ref != name} for name, rows in data.items()}
    ordered = sorted((n for n in names if algorithms[n]['successes']==len(pairs)),
                     key=lambda n: algorithms[n]['metrics']['distance95']['mean'])
    candidate = 'bafm_guarded' if 'bafm_guarded' in names else 'bafm' if 'bafm' in names else None
    supported = False
    if candidate and comparisons[candidate]:
        supported = all(c['relative_distance_reduction_pct']['ci95'] is not None
                        and c['relative_distance_reduction_pct']['ci95'][0] > 0
                        and c['success_difference']['mean'] >= 0
                        for c in comparisons[candidate].values())
    safety_ok = False
    if candidate:
        def nonworse_safety(ref):
            return all(algorithms[candidate][k] is not None and algorithms[ref][k] is not None
                       and algorithms[candidate][k] <= algorithms[ref][k]
                       for k in ('collision_count', 'planning_failures'))
        safety_ok = all(nonworse_safety(ref) for ref in references if ref != candidate)
    supported = supported and safety_ok
    full_success_baselines = [n for n in ordered if n != candidate]
    strongest = full_success_baselines[0] if full_success_baselines else None
    reduction = None
    if candidate and strongest and algorithms[candidate]['successes'] == len(pairs):
        denominator = algorithms[strongest]['metrics']['distance95']['mean']
        if denominator > 0:
            reduction = 100*(1-algorithms[candidate]['metrics']['distance95']['mean']/denominator)
    target_check = dict(strongest_full_success_comparison=strongest,
                        reduction_in_mean_distance_percent=reduction,
                        descriptive_distance_improved=reduction is not None and reduction > 0,
                        no_increase_in_recorded_collisions_or_planning_failures=safety_ok,
                        material_computational_cost_increase_threshold_predefined=False,
                        note='Ratio of episode means, distinct from mean paired percentage reduction. This is descriptive development evidence only; costs and held-out generalization remain unestablished.')
    report = dict(source=str(source), experiment=experiment,
                  assessed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                  coverage_target=.95, maps=sorted({m for m, _ in pairs}), seeds=sorted({s for _, s in pairs}),
                  independent_map_count=len({m for m, _ in pairs}), episodes_per_algorithm=len(pairs),
                  expected_configs=names, design_verified_from_explicit_args=expected is not None and expected_configs is not None,
                  protocol=common, configs=configs, source_metadata=metadata,
                  learned_checkpoint_sha256=next(iter(learned_hashes)) if learned_hashes else None,
                  computational_budget=budget, extra_rerank_samples_identical=len(extras)==1,
                  initial_performance_target=target_check,
                  algorithms=algorithms, gate_diagnostics=gates, comparisons=comparisons,
                  per_map={name: {str(m): aggregate([r for r in rows if r['map_index']==m])
                                  for m in sorted({r['map_index'] for r in rows})} for name, rows in data.items()},
                  descriptive_distance_ranking_among_full_success=ordered,
                  candidate=candidate,
                  decision='POSITIVE_DEVELOPMENT_EVIDENCE_ONLY' if supported else 'NO_GO_FOR_SUPERIORITY_CLAIM',
                  explanation='Paired distance evidence against the named controls supports a positive development signal only; independent held-out confirmation is required.' if supported else 'This completed development comparison does not establish a distance advantage over all named controls. Do not claim best performance.',
                  limitations=['Base candidate counts and horizons are checked equal; extra reranking samples are '+('identical' if len(extras)==1 else 'different and confound equal-budget comparisons')+'. Gradient updates and direct edge conditioning have different costs; recorded planning/adaptation must also be examined.',
                               'No material-computation-increase threshold was preregistered; the global performance objective is not declared complete.',
                               'Development maps have been used for design decisions, not an untouched final test.',
                               'Only '+str(len({m for m, _ in pairs}))+' map clusters; bootstrap intervals are exploratory and do not create independent evidence.',
                               'Distance/time comparisons are conditioned on joint success; all success counts are retained.',
                               'Timing is modeled travel plus measured computation and may reflect shared-host/cold-start effects.',
                               'Gate predictions and overrides are heuristic evidence, not guaranteed performance improvement.',
                               'Positive development evidence is not a novelty, patentability, or legal assessment.'],
                  bootstrap=dict(unit='map, retaining all seeds', samples=10000, seed=7), source_sha256=hashes)
    return report, [r for rows in data.values() for r in rows]


def write_assessment(output, report, episodes):
    output = project_path(output)
    validate_output(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'assessment.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    write_csv(output/'episodes95.csv', episodes)
    summary = [dict(algorithm=name, episodes=r['episodes'], successes=r['successes'],
                    **{key:r['metrics'][key]['mean'] for key in METRICS},
                    collisions=r['collision_count'], planning_failures=r['planning_failures'],
                    effective_gate_overrides=report['gate_diagnostics'][name]['executed_reference_deviations'])
               for name,r in report['algorithms'].items()]
    write_csv(output/'summary95.csv', summary)
    paired = [dict(algorithm=name, reference=ref, paired_episodes=r['paired_episodes'],
                   equal_executed_paths=r['equal_executed_paths'],
                   distance_difference_m=r['distance_difference_m']['mean'],
                   distance_difference_ci95_low=r['distance_difference_m']['ci95'][0] if r['distance_difference_m']['ci95'] else None,
                   distance_difference_ci95_high=r['distance_difference_m']['ci95'][1] if r['distance_difference_m']['ci95'] else None,
                   relative_distance_reduction_pct=r['relative_distance_reduction_pct']['mean'],
                   relative_reduction_ci95_low=r['relative_distance_reduction_pct']['ci95'][0] if r['relative_distance_reduction_pct']['ci95'] else None,
                   relative_reduction_ci95_high=r['relative_distance_reduction_pct']['ci95'][1] if r['relative_distance_reduction_pct']['ci95'] else None)
              for name, refs in report['comparisons'].items() for ref, r in refs.items()]
    if paired: write_csv(output/'paired_comparisons.csv', paired)
    lines = ['# Final development assessment', '', f"**Decision: {report['decision']}**", '', report['explanation'], '',
             '모든 에피소드에서 95% coverage에 도달한 최상위 비교군과 평균 이동 거리를 비교합니다.', '',
             '`'+json.dumps(report['initial_performance_target'])+'`', '',
             f"Source: `{report['source']}`. Assessed: {report['assessed_at']}.", '',
             f"{report['independent_map_count']} map clusters, {len(report['seeds'])} seeds, {report['episodes_per_algorithm']} episodes per algorithm. This is a limited development comparison.", '',
             '| Algorithm | Success95 | Distance95 (m) | Modeled time95 (s) | Repeated travel (m) | Adaptation (s) | Collisions | Planning failures | Effective gate overrides |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        def fmt(key): return 'unknown' if r[key] is None else f'{r[key]:.3f}'
        lines.append(f"| {r['algorithm']} | {r['successes']}/{r['episodes']} | {fmt('distance95')} | {fmt('time95')} | {fmt('redundant_distance')} | {fmt('adaptation_seconds')} | {r['collisions']} | {r['planning_failures']} | {r['effective_gate_overrides']} |")
    lines += ['', 'Effective gate overrides compare the actually executed edge with the retained frozen-reference candidate at that same decision. Full-path equality against the named controls is separately reported below.', '',
              '| Algorithm | Reference | Mean distance difference (m) | Map-bootstrap 95% CI (m) | Identical paths |',
              '|---|---|---:|---:|---:|']
    for r in paired:
        lines.append(f"| {r['algorithm']} | {r['reference']} | {r['distance_difference_m']} | [{r['distance_difference_ci95_low']}, {r['distance_difference_ci95_high']}] | {r['equal_executed_paths']}/{r['paired_episodes']} |")
    lines += ['', 'Negative distance differences favor the algorithm. Confidence intervals resample maps, keeping their seeds together. A 95% confidence level is distinct from the 95% coverage threshold.', '',
              *[f'- {note}' for note in report['limitations']], '',
              '[Machine-readable full assessment and source hashes](assessment.json) · [Episode CSV](episodes95.csv) · [Summary CSV](summary95.csv) · [Paired CSV](paired_comparisons.csv)', '',
              'Original traces/results were read only. Source files were hashed before use and checked again after reading.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep',required=True);p.add_argument('--output',required=True)
    p.add_argument('--expected-configs','--configs',dest='configs',nargs='+')
    p.add_argument('--expected-maps','--maps',dest='maps',type=int,nargs='+')
    p.add_argument('--expected-seeds','--seeds',dest='seeds',type=int,nargs='+')
    a=p.parse_args()
    report, episodes=assess(a.sweep,a.configs,a.maps,a.seeds)
    write_assessment(a.output,report,episodes)
    print(json.dumps(dict(output=str(project_path(a.output)), decision=report['decision'],
                         ranking=report['descriptive_distance_ranking_among_full_success']),indent=2))


if __name__=='__main__':main()
