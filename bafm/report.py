"""Per-map and pooled bootstrap CIs; paired success-conditioned comparisons."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from bafm.paths import project_path
import numpy as np
from bafm.coverage import metric_keys


def interval(values, seed=0):
    values = np.asarray(values, dtype=float)
    if not len(values): return dict(n=0, mean=None, ci95=None)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(2000, len(values)), replace=True).mean(1)
    return dict(n=len(values), mean=float(values.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def summarize(rows):
    metrics = ('success95', 'distance95', 'time95', 'distance', 'coverage', 'efficiency',
               'redundant_distance', 'collision_rate', 'planning_failures', 'inference_mean', 'adaptation_seconds')
    metrics += tuple(k for k in ('success100', 'distance100', 'time100', 'success_target', 'distance_target', 'time_target', 'remaining_free_cells') if all(k in r for r in rows))
    return {key: interval([r[key] for r in rows if r[key] is not None]) for key in metrics}


def main():
    p = argparse.ArgumentParser(); p.add_argument('runs', nargs='+'); a = p.parse_args()
    reports, all_rows = {}, {}
    for run in a.runs:
        rows = [json.loads(line) for line in (project_path(run)/'episodes.jsonl').read_text().splitlines()]
        groups = defaultdict(list)
        for r in rows: groups[r.get('map_file', str(r['map_index']))].append(r)
        reports[run] = dict(pooled=summarize(rows), per_environment={k:summarize(v) for k,v in groups.items()})
        all_rows[run] = {(r.get('map_file', str(r['map_index'])),r['seed']):r for r in rows}
    target, success_key, distance_key, time_key = metric_keys([r for rows in all_rows.values() for r in rows.values()])
    comparisons = {}
    if len(a.runs)>1:
        base = all_rows[a.runs[0]]
        for run in a.runs[1:]:
            other = all_rows[run]; keys = base.keys() & other.keys()
            paired = [1-other[k][distance_key]/base[k][distance_key] for k in keys
                      if base[k][distance_key] and other[k][distance_key] is not None]
            comparisons[run] = dict(relative_distance_reduction_on_joint_success=interval(paired), paired_episodes=len(keys),
                success_rate_difference=interval([int(other[k][success_key])-int(base[k][success_key]) for k in keys]))
    print(json.dumps(dict(coverage_target=target, primary_distance_metric=distance_key, runs=reports, compared_to=a.runs[0], comparisons=comparisons,
                         caveat='Episode bootstrap; pooled intervals treat episodes as independent. Distance-to-target excludes failures; report success alongside it. Use per-map results and a map-cluster bootstrap for publication.'), indent=2))


if __name__ == '__main__':
    main()
