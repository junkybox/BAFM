"""Extract first-95%-coverage metrics from saved trajectories, without rerunning policies."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from bafm.paths import project_path, validate_output


METRICS = ('distance95', 'time95', 'steps', 'redundant_distance', 'efficiency',
           'inference_ms', 'adaptation_seconds', 'planning_seconds')
ORDER = ('classical', 'static', 'rerank', 'online', 'bafm', 'dare')


def at95(summary, trace):
    """Truncate every time/distance/feedback statistic at the first crossing.

    Older traces lack per-step collision/failure events. Zero full-episode counts
    imply zero prefix counts; a positive full-episode count cannot be localized.
    """
    if len(trace) != summary['steps']:
        raise ValueError('Incomplete trace')
    total = summary.get('total_free_cells')

    def reached(row):
        if total is not None and 'remaining_free_cells' in row:
            return 100 * (total - row['remaining_free_cells']) >= 95 * total
        return row['coverage'] >= .95

    initial = summary['initial_coverage'] >= .95
    end = 0 if initial else next((i+1 for i, row in enumerate(trace) if reached(row)), None)
    success = end is not None
    prefix = trace[:end] if success else trace
    last = prefix[-1] if prefix else {}
    distance = last.get('distance', 0.)
    elapsed = last.get('time', 0.)
    result = dict(map_index=summary['map_index'], map_file=summary.get('map_file'),
                  seed=summary['seed'], coverage_target=.95, success95=success,
                  distance95=distance if success else None,
                  time95=elapsed if success else None,
                  steps=len(prefix), coverage=last.get('coverage', summary['initial_coverage']),
                  distance_observed=distance, time_observed=elapsed,
                  redundant_distance=last.get('redundant_distance', 0.),
                  efficiency=sum(row['gain'] for row in prefix)/max(distance, 1e-9),
                  inference_ms=float(np.mean([row['inference_seconds'] for row in prefix]))*1000 if prefix else 0.,
                  adaptation_seconds=sum(row.get('adapt_seconds', 0.) for row in prefix),
                  planning_seconds=sum(row['planning_seconds'] for row in prefix),
                  fallbacks=sum(bool(row['fallback']) for row in prefix),
                  adaptation_attempts=sum('adapt_accepted' in row for row in prefix),
                  accepted_updates=sum(bool(row.get('adapt_accepted', False)) for row in prefix),
                  stop_reason='coverage95' if success else summary['stop_reason'])
    for key in ('collision_count', 'planning_failures'):
        count = summary.get(key)
        result[key] = 0 if initial else count if count == 0 or not success else None
    for key in ('distance95', 'time95'):
        expected = summary[key]
        actual = result[key]
        if (expected is None) != (actual is None) or (
                expected is not None and not math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-8)):
            raise ValueError(f'Stored {key} does not match the first crossing')
    if success != summary['success95']:
        raise ValueError('Stored success95 does not match trace')
    return result


def estimate(rows, key, seed=7):
    """Map-cluster bootstrap: retain all seeds from a sampled map together."""
    usable = [r for r in rows if r.get(key) is not None]
    if not usable:
        return dict(n=0, maps=0, mean=None, ci95=None)
    maps = sorted({r['map_index'] for r in usable})
    groups = [[r[key] for r in usable if r['map_index'] == m] for m in maps]
    sums = np.array([sum(g) for g in groups])
    counts = np.array([len(g) for g in groups])
    indices = np.random.default_rng(seed).integers(len(maps), size=(10000, len(maps)))
    means = sums[indices].sum(1)/counts[indices].sum(1)
    return dict(n=len(usable), maps=len(maps), mean=float(sums.sum()/counts.sum()),
                ci95=np.quantile(means, [.025, .975]).tolist())


def aggregate(rows):
    result = dict(episodes=len(rows), successes=sum(r['success95'] for r in rows),
                  metrics={key: estimate(rows, key) for key in METRICS})
    for key in ('collision_count', 'planning_failures', 'fallbacks', 'adaptation_attempts', 'accepted_updates'):
        result[key] = sum(r[key] for r in rows) if all(r[key] is not None for r in rows) else None
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from bafm.visualize import COLORS

    groups = report['algorithms']
    names = list(groups)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    for ax, key, title, unit in zip(
            axes.flat, ('distance95', 'time95', 'redundant_distance', 'adaptation_seconds'),
            ('Distance to 95% coverage', 'Modeled time to 95% coverage',
             'Repeated-edge travel through 95%', 'Reward fitting + adaptation through 95%'),
            ('m', 's', 'm', 's')):
        for i, name in enumerate(names):
            metric = groups[name]['metrics'][key]
            if metric['mean'] is None:
                continue
            mean = metric['mean']
            low, high = metric['ci95']
            ax.bar(i, mean, color=COLORS.get(name, '#777'), alpha=.8)
            ax.vlines(i, low, high, color='#222', linewidth=1.5)
            ax.hlines([low, high], i-.08, i+.08, color='#222', linewidth=1.5)
            ax.text(i, high, f'{mean:.2f}', ha='center', va='bottom', fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=15)
        ax.set(title=title, ylabel=unit)
        ax.grid(axis='y', alpha=.2)
        ax.margins(y=.15)
    successes = ', '.join(f"{name}: {r['successes']}/{r['episodes']}" for name, r in groups.items())
    date = report['experiment']['started_at'][:10]
    fig.suptitle(f'{date} experiment: first 95% coverage crossing\n'
                 'Bars: episode means; whiskers: 95% confidence intervals resampling maps\n'
                 + successes, fontsize=11)
    fig.savefig(output/'comparison95.png', dpi=160)
    fig.savefig(output/'comparison95.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = project_path(args.sweep), project_path(args.output)
    validate_output(output)
    if output.exists():
        raise FileExistsError(f'Preserve existing report: {output}')
    data, hashes, source_targets = {}, {}, set()
    folders = [p for p in source.iterdir() if p.is_dir() and (p/'episodes.jsonl').exists()]
    folders.sort(key=lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name))
    for folder in folders:
        path = folder/'episodes.jsonl'
        hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
        originals = [json.loads(line) for line in path.read_text().splitlines()]
        rows = []
        for row in originals:
            source_targets.add(row.get('coverage_target', .95))
            path = folder/f"trace_{row['map_index']}_{row['seed']}.json"
            hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(dict(algorithm=folder.name, **at95(row, json.loads(path.read_text()))))
        data[folder.name] = rows
    if not data:
        raise ValueError('No episodes found')
    if len(source_targets) != 1 or min(source_targets) < .95:
        raise ValueError('Source protocols must match and run at least to 95%')
    pairs = [{(r['map_index'], r['map_file'], r['seed']) for r in rows} for rows in data.values()]
    if any(len(p) != len(rows) for p, rows in zip(pairs, data.values())) or any(p != pairs[0] for p in pairs):
        raise ValueError('Algorithms must have unique, matching map/seed episodes')
    report = dict(source=str(source), experiment=json.loads((source/'experiment.json').read_text()),
                  analysis_date=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                  coverage_target=.95, source_coverage_target=next(iter(source_targets)),
                  bootstrap=dict(unit='map (seeds kept together)', samples=10000, seed=7),
                  algorithms={name: aggregate(rows) for name, rows in data.items()},
                  per_environment={name: {str(m): aggregate([r for r in rows if r['map_index'] == m])
                                         for m in sorted({r['map_index'] for r in rows})}
                                   for name, rows in data.items()})
    if 'bafm' in data:
        report['bafm_vs_baseline'] = {}
        bafm = {(r['map_index'], r['seed']): r for r in data['bafm']}
        for name, rows in data.items():
            if name == 'bafm':
                continue
            paired = []
            for baseline in rows:
                current = bafm[baseline['map_index'], baseline['seed']]
                if baseline['distance95'] and current['success95']:
                    paired.append(dict(map_index=baseline['map_index'],
                                       reduction_percent=100*(1-current['distance95']/baseline['distance95']),
                                       distance_difference=current['distance95']-baseline['distance95']))
            report['bafm_vs_baseline'][name] = dict(
                relative_distance_reduction_percent=estimate(paired, 'reduction_percent'),
                distance_difference_m=estimate(paired, 'distance_difference'))
    output.mkdir(parents=True, exist_ok=False)
    (output/'report95.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (output/'source_hashes.json').write_text(json.dumps(hashes, indent=2))
    write_csv(output/'episodes95.csv', [r for rows in data.values() for r in rows])
    pooled = [dict(algorithm=name, episodes=r['episodes'], successes=r['successes'],
                   **{key: r['metrics'][key]['mean'] for key in METRICS},
                   collision_count=r['collision_count'], planning_failures=r['planning_failures'])
              for name, r in report['algorithms'].items()]
    write_csv(output/'summary95.csv', pooled)
    per_map = [dict(algorithm=name, map_index=m, episodes=r['episodes'], successes=r['successes'],
                    **{key: r['metrics'][key]['mean'] for key in METRICS})
               for name, maps in report['per_environment'].items() for m, r in maps.items()]
    write_csv(output/'per_map95.csv', per_map)
    make_plot(report, output)
    lines = ['# First-95%-coverage metrics', '',
             f'Source experiment: `{source}`. Analysis: {report["analysis_date"]}.', '',
             'This is a retrospective first-crossing analysis of the saved trajectories, not a new evaluation. '
             'Every prefix includes the entire step that first reaches at least 95%; no fractional-step interpolation is used. '
             'Stored distance95/time95 are checked against those steps. All other metrics are recomputed from the prefix.', '',
             '| Algorithm | Success | Distance95 (m) | Modeled time95 (s) | Repeated-edge travel (m) | Adaptation (s) |',
             '|---|---:|---:|---:|---:|---:|']
    for row in pooled:
        def fmt(key):
            return 'N/A' if row[key] is None else f'{row[key]:.3f}'
        lines.append(f"| {row['algorithm']} | {row['successes']}/{row['episodes']} | {fmt('distance95')} | {fmt('time95')} | {fmt('redundant_distance')} | {fmt('adaptation_seconds')} |")
    lines += ['', '![95% coverage comparison](comparison95.png)', '',
              '- [Episode metrics](episodes95.csv), [pooled means](summary95.csv), [per-map means](per_map95.csv).',
              '- [Full report with map-bootstrap confidence intervals](report95.json), [PDF figure](comparison95.pdf).', '',
              'Distance95/time95 exclude failures; success counts are reported separately. '
              'Compute and repeated-edge metrics cover the prefix, or the full available trace for a failed episode. '
              'Inference latency is averaged within each episode, then across episodes; it includes cold-start effects. '
              'Modeled time is recorded travel time plus planning and adaptation, not independent wall-clock deployment time. '
              'The shared-host timing differences should not be treated as proven algorithmic speedups.', '',
              'Collision/failure events were not logged per step. A zero full-run total establishes a zero prefix total; '
              'positive totals cannot be localized to a truncated prefix and are left unknown. '
              'Efficiency is newly observed free area divided by distance. '
              'Confidence intervals resample maps (10,000 draws, seed 7), keeping their episode seeds together; '
              'the 95% confidence level is distinct from the 95% coverage threshold.', '',
              'Original 100% metrics, traces, checkpoints, and GIFs are unchanged. No new simulation or GIF replay was run.', '',
              'Reproduce into a new output directory:', '', '```bash',
              f'python -m bafm.milestone95_report --sweep {source} --output <new-output-directory>', '```']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(output), summary=pooled), indent=2))


if __name__ == '__main__':
    main()
