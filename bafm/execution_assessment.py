"""Read-only performance and command-law audit of a completed execution sweep."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from bafm.final_assessment import assess, paired_report
from bafm.milestone95_report import estimate
from bafm.paths import project_path, validate_output


TOLERANCE = 1e-7


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(record, key, size=None, probability=False):
    value = np.asarray(record[key], dtype=np.float64)
    _require(value.ndim == 1 and len(value) and np.isfinite(value).all(), f'Invalid {key}')
    if size is not None:
        _require(len(value) == size, f'Incorrect length: {key}')
    if probability:
        _require((value >= 0).all() and abs(float(value.sum())-1.) <= TOLERANCE,
                 f'Unnormalized or negative distribution: {key}')
    return value


def audit_decision(record, config):
    """Audit a logged, actually executed decision without inventing a map replay."""
    reference = _vector(record, 'execution_reference_probs', probability=True)
    q = _vector(record, 'execution_action_probs', len(reference), probability=True)
    base = _vector(record, 'execution_base_probs', len(q), probability=True)
    log_base = _vector(record, 'execution_base_log_probs', len(q))
    _require((reference > 0).all(), 'Execution reference must have full support')
    expected_reference = (1-config['edge_mixture'])*base+config['edge_mixture']/len(base)
    expected_reference /= expected_reference.sum()
    _require(np.allclose(reference, expected_reference, atol=1e-10, rtol=1e-7), 'Reference differs from configured broadened base')
    _require(np.allclose(np.exp(log_base), base, rtol=1e-7, atol=1e-12), 'Base probabilities/log probabilities disagree')
    positive = q > 0
    divergence = float(np.sum(q[positive]*(np.log(q[positive])-np.log(reference[positive]))))
    base_divergence = float(np.sum(q[positive]*(np.log(q[positive])-log_base[positive])))
    for key, actual in (('execution_kl', divergence), ('execution_kl_to_base', base_divergence)):
        logged = float(record[key])
        _require(math.isfinite(logged) and math.isclose(logged, actual, abs_tol=TOLERANCE, rel_tol=1e-7),
                 f'Incorrect logged {key}')
    enabled = bool(config.get('execution_kl', True))
    _require(record['execution_kl_enabled'] == enabled, 'Config/trace KL switch mismatch')
    if enabled:
        _require(divergence <= config['edge_kl']+TOLERANCE, 'Final execution KL exceeds configured budget')
    actions = record['execution_actions']
    _require(len(actions) == len(q) and all(np.asarray(a).shape == (2,) and np.isfinite(a).all() for a in actions),
             'Invalid executed action coordinates')
    _require(len({tuple(a) for a in actions}) == len(actions), 'Duplicate physical action classes')
    selected = record['execution_selected_class']
    _require(isinstance(selected, int) and not isinstance(selected, bool) and 0 <= selected < len(q), 'Invalid selected class')
    probability = float(record['execution_selected_probability'])
    _require(math.isfinite(probability) and probability > 0 and
             math.isclose(probability, float(q[selected]), rel_tol=1e-10, abs_tol=0.), 'Invalid selected propensity')
    log_probability = math.log(float(q[selected]))
    if 'execution_selected_log_probability' in record:
        _require(math.isclose(float(record['execution_selected_log_probability']), log_probability,
                             abs_tol=TOLERANCE, rel_tol=1e-10), 'Selected log probability disagrees')
    _require(record['execution_certificate_valid'] is True, 'Executed action lacks a valid certificate')
    _require(record['execution_stop'] is False, 'Executed trace incorrectly marked STOP')
    for key in ('executed_target', 'execution_selected_action'):
        _require(np.array_equal(record[key], actions[selected]), f'{key} differs from sampled action')
    digest = record['execution_snapshot']
    _require(isinstance(digest, str) and len(digest) == 64 and
             all(c in '0123456789abcdef' for c in digest), 'Malformed snapshot digest')
    count = record['execution_candidate_count']
    _require(count == config['candidates'], 'Candidate count differs from configured budget')
    groups = record['execution_candidate_groups']
    _require(len(groups) == count and all(isinstance(i, int) and 0 <= i < len(q) for i in groups), 'Invalid candidate groups')
    counts = np.bincount(groups, minlength=len(q))
    _require(np.array_equal(counts, record['execution_candidate_class_counts']), 'Candidate class counts disagree')
    coverage = float(np.count_nonzero(counts)/len(q))
    _require(math.isclose(coverage, record['execution_candidate_class_coverage'], abs_tol=TOLERANCE), 'Candidate coverage disagrees')
    if count >= len(q):
        _require(coverage == 1., 'Candidate bank omitted an available class despite sufficient slots')
    ready = record['execution_reward_ready']
    active = record['execution_conditioning_active']
    _require(isinstance(ready, bool) and active == (config['mode'] == 'bafm' and ready), 'Conditioning occurred before validation or in frozen mode')
    if not active:
        _require(np.allclose(q, reference, atol=1e-12, rtol=1e-10), 'Inactive execution law differs from reference')
    immediate = _vector(record, 'execution_immediate_mean', len(q))
    std = _vector(record, 'execution_immediate_std', len(q))
    tails = _vector(record, 'execution_tail_values', len(q))
    events = _vector(record, 'execution_event_means', len(q))
    _require((std >= 0).all(), 'Negative reward uncertainty')
    _require(np.allclose(immediate+tails, events, atol=TOLERANCE, rtol=1e-7), 'Tail proxy was not included in logged event utility')
    tail_bound = config.get('execution_tail_weight', 1.)*config.get('execution_tail_clip', 5.)
    _require((np.abs(tails) <= tail_bound+TOLERANCE).all(), 'Tail proxy exceeds configured clip')
    mapping = record['execution_safe_target_map']
    valid = record['execution_valid_targets']
    _require(len(set(valid)) == len(valid) and all(isinstance(i, int) and 0 <= i < len(mapping) for i in valid), 'Invalid validated target indices')
    _require(all(isinstance(i, int) and i in valid for i in mapping), 'Safety map points to invalid target')
    _require(all(mapping[i] == i for i in valid), 'Safe target unexpectedly remapped')
    bank = record.get('execution_candidate_sequences')
    if bank is not None:
        _require(len(bank) == count and all(1 <= len(sequence) <= config['horizon'] and
                 len(set(sequence)) == len(sequence) and all(i in valid for i in sequence)
                 for sequence in bank), 'Invalid saved candidate sequence bank')
        bank_means = _vector(record, 'execution_candidate_means', count)
        bank_stds = _vector(record, 'execution_candidate_stds', count)
        _require((bank_stds >= 0).all(), 'Negative candidate uncertainty')
        first_groups = {}
        for sequence, group in zip(bank, groups):
            _require(sequence[0] not in first_groups or first_groups[sequence[0]] == group,
                     'One candidate target assigned to different physical action classes')
            first_groups[sequence[0]] = group
        recomputed_tails = np.zeros(len(q))
        groups_array = np.asarray(groups)
        for group in range(len(q)):
            members = groups_array == group
            if members.any():
                residual = float(np.mean(bank_means[members]-immediate[group]))
                recomputed_tails[group] = np.clip(residual, -config.get('execution_tail_clip', 5.),
                    config.get('execution_tail_clip', 5.))*config.get('execution_tail_weight', 1.)
        _require(np.allclose(tails, recomputed_tails, atol=TOLERANCE, rtol=1e-7),
                 'Tail statistic disagrees with saved candidate bank')
        slot = record['execution_selected_candidate']
        members = np.flatnonzero(groups_array == selected)
        if len(members):
            _require(isinstance(slot, int) and slot in members, 'Within-class selection changed the sampled action class')
            scores = bank_means-config['reward_lcb']*bank_stds
            _require(math.isclose(float(scores[slot]), float(scores[members].max()),
                                 abs_tol=1e-6, rel_tol=1e-6), 'Selected suffix is not the within-class maximum')
        else:
            _require(slot is None and record['execution_singleton_sequence'] is True,
                     'Unsampled action class used an unrecorded candidate')
    remapped = sum(i != target for i, target in enumerate(mapping))
    fallback_mass = record.get('execution_fallback_base_mass')
    if fallback_mass is not None:
        _require(math.isfinite(fallback_mass) and 0 <= fallback_mass <= 1+TOLERANCE, 'Invalid logged fallback base mass')
        if not remapped:
            _require(abs(fallback_mass) <= TOLERANCE, 'Fallback mass without remapped targets')
    if 'execution_fallback_target_count' in record:
        _require(record['execution_fallback_target_count'] == remapped, 'Fallback target count disagrees')
    return dict(step=record['step'], classes=len(q), candidate_count=count,
                candidate_class_coverage=coverage, reward_ready=ready, conditioning_active=active,
                execution_kl=max(0., divergence), kl_to_original_safe_base=max(0., base_divergence),
                kl_budget=config['edge_kl'], kl_enabled=enabled, nonzero_kl=divergence > 1e-10,
                selected_probability=probability, selected_log_probability=log_probability,
                remapped_target_count=remapped, fallback_base_mass=fallback_mass,
                selected_fallback=bool(record.get('execution_selected_fallback', False)),
                certificate_valid=True, snapshot_digest=digest)


def execution_assessment(source, configs, maps, seeds):
    for label, values in (('configs', configs), ('maps', maps), ('seeds', seeds)):
        _require(bool(values) and len(values) == len(set(values)), f'{label} must be nonempty and unique')
    # Reuse strict design, checkpoint, source, coverage and trace validation.
    # The legacy candidate ranking/decision is intentionally not carried over.
    verified, episodes = assess(source, configs, maps, seeds)
    source = project_path(source)
    hashes = dict(verified['source_sha256'])

    def checked_json(path):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        _require(hashes.get(str(path), digest) == digest, f'Source changed during audit: {path}')
        hashes[str(path)] = digest
        return json.loads(raw)

    paths, audit_rows, audits, terminal_events = {}, [], {}, {}
    grouped = {name:[r for r in episodes if r['algorithm'] == name] for name in configs}
    for name in configs:
        config = verified['configs'][name]
        rows, paths[name], terminals = [], {}, []
        summaries = source/name/'episodes.jsonl'
        raw = summaries.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == hashes[str(summaries)], 'Episode summaries changed during audit')
        original = {(r['map_index'], r['seed']):r for r in map(json.loads, raw.splitlines())}
        for episode in grouped[name]:
            episode['compute_seconds'] = episode['planning_seconds']+episode['adaptation_seconds']
            mi, seed = episode['map_index'], episode['seed']
            trace = checked_json(source/name/f'trace_{mi}_{seed}.json')
            paths[name][mi, seed] = [r['executed_target'] for r in trace[:episode['steps']]]
            if not config.get('execution_control', False):
                continue
            for record in trace:
                try:
                    row = dict(algorithm=name, map_index=mi, seed=seed, **audit_decision(record, config))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f'{name} map={mi} seed={seed} step={record.get("step")}: {error}') from error
                rows.append(row); audit_rows.append(row)
            summary = original[mi, seed]
            terminal = summary.get('execution_terminal_diagnostics')
            if terminal is not None:
                _require(summary['planning_failures'] > 0 and not summary['success_target'], 'Unexplained terminal execution rejection')
                reason = summary['stop_reason']
                if reason == 'no_safe_route':
                    _require(terminal['execution_stop'] and terminal['execution_action_probs'] == [1.] and
                             terminal['execution_actions'] == [None], 'Invalid terminal STOP record')
                elif reason == 'stale_execution_snapshot':
                    _require(terminal['execution_certificate_valid'] is False, 'Stale terminal lacks certificate rejection')
                else:
                    raise ValueError(f'Unexpected execution terminal reason: {reason}')
                terminals.append(dict(map_index=mi, seed=seed, reason=reason))
        if config.get('execution_control', False):
            audits[name] = dict(executed_decisions=len(rows), ready_decisions=sum(r['reward_ready'] for r in rows),
                conditioned_decisions=sum(r['conditioning_active'] for r in rows),
                nonzero_kl_decisions=sum(r['nonzero_kl'] for r in rows),
                maximum_execution_kl=max((r['execution_kl'] for r in rows), default=0.),
                mean_execution_kl=float(np.mean([r['execution_kl'] for r in rows])) if rows else 0.,
                maximum_kl_to_original_safe_base=max((r['kl_to_original_safe_base'] for r in rows), default=0.),
                remapped_target_entries=sum(r['remapped_target_count'] for r in rows),
                decisions_with_remapped_targets=sum(r['remapped_target_count'] > 0 for r in rows),
                fallback_base_mass_logged_decisions=sum(r['fallback_base_mass'] is not None for r in rows),
                summed_fallback_base_mass=sum(r['fallback_base_mass'] or 0. for r in rows) if rows and all(r['fallback_base_mass'] is not None for r in rows) else None,
                selected_fallback_decisions=sum(r['selected_fallback'] for r in rows),
                minimum_candidate_class_coverage=min((r['candidate_class_coverage'] for r in rows), default=None),
                invalid_executed_certificates=0, probability_audit_passed=True,
                terminal_rejections=len(terminals))
            terminal_events[name] = terminals
    for name, digest in hashes.items():
        _require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, f'Source changed during audit: {name}')
    algorithms = verified['algorithms']
    for name in configs:
        algorithms[name]['metrics']['compute_seconds'] = estimate(grouped[name], 'compute_seconds')
        for mi in maps:
            verified['per_map'][name][str(mi)]['metrics']['compute_seconds'] = estimate(
                [row for row in grouped[name] if row['map_index'] == mi], 'compute_seconds')
    active = 'bafm_execution' if 'bafm_execution' in grouped else None
    references = [n for n in ('rerank', 'execution_frozen', 'bafm_execution_immediate') if n in grouped]
    comparisons = {name:paired_report(grouped[active], grouped[name], paths[active], paths[name])
                   for name in references if name != active} if active else {}
    report = {key:verified[key] for key in ('experiment', 'protocol', 'configs', 'source_metadata',
               'learned_checkpoint_sha256', 'computational_budget', 'extra_rerank_samples_identical',
               'per_map', 'bootstrap')}
    report.update(source=str(source), assessed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        expected_configs=configs, maps=maps, seeds=seeds, independent_map_count=len(maps),
        episodes_per_algorithm=len(maps)*len(seeds), explicit_design_verified=True,
        coverage_target=.95, algorithms=algorithms, execution_audit=audits,
        terminal_execution_rejections=terminal_events, active_policy=active, comparisons=comparisons,
        all_episodes_reached95=all(r['success95'] for r in episodes),
        assessment_scope='DESCRIPTIVE_DEVELOPMENT_ONLY', performance_superiority_established=False,
        source_sha256=hashes,
        limitations=[
            f'{len(maps)}개 map cluster의 development 결과입니다. bootstrap 반복 횟수가 독립 환경 수를 늘리지 않습니다.',
            'distance95/time95 평균은 성공 episode에 조건부이며 paired 차이는 두 policy가 모두 성공한 pair에 조건부입니다. 실패 episode는 success/failure 표에서 제외하지 않습니다.',
            'execution KL bound의 reference는 safety mapping 후 broadened reference입니다. original checkpoint의 safe action marginal에 대한 KL은 별도로 보고하며 같은 bound를 주장하지 않습니다.',
            'execution probabilities와 KL은 belief state 및 sampled suffix context에 조건부입니다. reference가 suffix bank와 독립일 때 같은 belief에서 bank를 marginalize한 KL도 convexity bound를 따릅니다. 서로 다른 policy trajectory의 KL이나 장기 성능 보장은 아닙니다.',
            'snapshot certificate는 저장된 valid flag, digest 형식, propensity 및 actual action 일치를 검사했습니다. 전체 belief snapshot이 trace에 없으므로 occupancy map을 재구성한 독립 safety proof는 아닙니다.',
            'remapped target 수는 action-level fallback 발생 횟수와 다릅니다. 원래 frontier를 추출하지 않는 controller에서 fallback=False는 fallback probability mass가 0이라는 뜻이 아닙니다. mass가 기록되지 않은 trace에는 추정값을 만들지 않습니다.',
            'compute_seconds는 planning_seconds+adaptation_seconds이며 inference는 planning에 포함되므로 중복 합산하지 않습니다. GIF rendering은 평가 timing에서 제외됩니다.',
            '동일 candidate count는 동일한 실제 계산 비용을 보장하지 않습니다. recorded compute와 inference latency를 함께 비교해야 합니다.',
            'Gaussian event와 suffix utility는 reward-model/proxy 가정에 의존합니다. conditional KL 검증은 coverage 또는 return 개선을 증명하지 않습니다.'])
    return report, episodes, audit_rows


def write_execution_assessment(output, report, episodes, audit_rows):
    output = project_path(output); validate_output(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'assessment.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    write_csv(output/'episodes95.csv', episodes)
    summaries = []
    for name, result in report['algorithms'].items():
        summaries.append(dict(algorithm=name, episodes=result['episodes'], successes95=result['successes'],
            **{key:metric['mean'] for key, metric in result['metrics'].items()},
            collision_count=result['collision_count'], planning_failures=result['planning_failures']))
    write_csv(output/'summary95.csv', summaries)
    if audit_rows:
        write_csv(output/'execution_decisions.csv', audit_rows)
    write_csv(output/'source_sha256.csv', [dict(path=p, sha256=digest) for p, digest in report['source_sha256'].items()])
    paired_rows = []
    for reference, comparison in report['comparisons'].items():
        row = dict(algorithm=report['active_policy'], reference=reference,
                   paired_episodes=comparison['paired_episodes'], equal_executed_paths=comparison['equal_executed_paths'])
        for metric in ('distance_difference_m', 'relative_distance_reduction_pct', 'time_difference_s', 'success_difference'):
            value = comparison[metric]
            row.update({metric:value['mean'], metric+'_n':value['n'],
                        metric+'_ci95_low':value['ci95'][0] if value['ci95'] else None,
                        metric+'_ci95_high':value['ci95'][1] if value['ci95'] else None})
        paired_rows.append(row)
    if paired_rows:
        write_csv(output/'paired_comparisons.csv', paired_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    korean_font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    names = list(report['algorithms'])
    for ax, metric, title, unit in zip(axes.flat,
            ('distance95', 'time95', 'compute_seconds', 'inference_ms'),
            ('95% coverage 도달 거리 (성공 episode)', '95% coverage 도달 modeled time (성공 episode)',
             '95% 도달 또는 종료까지 planning + adaptation', 'episode별 평균 inference latency'), ('m', 's', 's', 'ms')):
        for i, name in enumerate(names):
            value = report['algorithms'][name]['metrics'][metric]
            if value['mean'] is not None:
                ax.bar(i, value['mean'], color='#347ca5' if name == 'bafm_execution' else '#999999')
                if value['ci95']:
                    ax.vlines(i, *value['ci95'], color='black')
        ax.set_xticks(range(len(names)), names, rotation=15, ha='right', fontsize=8)
        ax.set_title(title, fontproperties=korean_font)
        ax.set_ylabel(unit); ax.grid(axis='y', alpha=.2)
    success = ', '.join(f"{r['algorithm']}: {r['successes95']}/{r['episodes']}" for r in summaries)
    fig.suptitle(f"{report['experiment']['started_at'][:10]} 개발 비교 · 독립 map cluster {report['independent_map_count']}개\n95% 도달: {success}\n오차 막대: map-cluster bootstrap 95% CI", fontproperties=korean_font, fontsize=10)
    fig.savefig(output/'comparison95.png', dpi=160); plt.close(fig)
    def number(value):
        return '해당 없음' if value is None else f'{value:.4f}'
    lines = ['# execution-control development 실험 평가', '',
        '명시한 config × map × seed 전체를 확인한 retrospective 평가입니다. '
        '**이 보고서는 전체 baseline 대비 성능 우위나 일반화 성능을 확정하지 않습니다.**', '',
        f"source: `{report['source']}`", f"평가 시각: {report['assessed_at']}", '',
        f"{len(names)} configs × {len(report['maps'])} maps × {len(report['seeds'])} seeds = {len(episodes)} episodes. "
        'coverage 기준은 95%이며 CI의 95% confidence level과 별개입니다.', '',
        '| Algorithm | Success95 | Distance95 (m) | Modeled time95 (s) | Compute (s) | Inference (ms) | Collisions | Planning failures |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['algorithm']} | {row['successes95']}/{row['episodes']} | {number(row['distance95'])} | {number(row['time95'])} | {number(row['compute_seconds'])} | {number(row['inference_ms'])} | {row['collision_count']} | {row['planning_failures']} |")
    lines += ['', '![95% coverage 비교](comparison95.png)', '',
              'distance/time은 성공 episode 평균입니다. compute/inference는 실패를 포함한 관측 구간을 사용합니다.', '',
              '| Active policy | Reference | Paired distance Δ (m) | Map-bootstrap 95% CI (m) | 유효 distance pairs | 동일 paths |',
              '|---|---|---:|---|---:|---:|']
    for row in paired_rows:
        lines.append(f"| {row['algorithm']} | {row['reference']} | {number(row['distance_difference_m'])} | [{number(row['distance_difference_m_ci95_low'])}, {number(row['distance_difference_m_ci95_high'])}] | {row['distance_difference_m_n']} | {row['equal_executed_paths']}/{row['paired_episodes']} |")
    lines += ['', '음수 distance Δ는 active policy의 이동거리가 더 짧다는 뜻입니다. seed를 함께 유지하여 map 단위로 bootstrap했습니다.', '',
              '| Controller | Audited decisions | Reward ready | Nonzero KL | Max execution KL | Max KL to original safe base | Remapped target entries | Terminal rejections |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in report['execution_audit'].items():
        lines.append(f"| {name} | {row['executed_decisions']} | {row['ready_decisions']} | {row['nonzero_kl_decisions']} | {number(row['maximum_execution_kl'])} | {number(row['maximum_kl_to_original_safe_base'])} | {row['remapped_target_entries']} | {row['terminal_rejections']} |")
    lines += ['', *['- '+text for text in report['limitations']], '',
              '[전체 JSON](assessment.json) · [episode CSV](episodes95.csv) · [summary CSV](summary95.csv) · '
              '[source SHA256](source_sha256.csv)', '',
              '원본 결과는 수정하지 않았습니다. 모든 source hash를 읽기 전후 확인하고 새 output directory에만 저장했습니다.']
    if audit_rows:
        lines += ['', '[각 decision의 probability/KL audit](execution_decisions.csv)']
    if paired_rows:
        lines += ['', '[paired comparisons CSV](paired_comparisons.csv)']
    (output/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--configs', nargs='+', required=True)
    parser.add_argument('--maps', nargs='+', type=int, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    args = parser.parse_args()
    report, episodes, decisions = execution_assessment(args.sweep, args.configs, args.maps, args.seeds)
    write_execution_assessment(args.output, report, episodes, decisions)
    print(json.dumps(dict(output=str(project_path(args.output)), episodes=len(episodes),
                         audited_execution_decisions=len(decisions), scope=report['assessment_scope'])))


if __name__ == '__main__':
    main()
