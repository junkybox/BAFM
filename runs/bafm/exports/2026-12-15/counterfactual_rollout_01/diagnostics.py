"""두 실험의 첫 이동 다양성, 95% 도달 거리와 시간별 coverage를 재계산한다."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def analyze(root, label):
    protocol = json.loads((root/'protocol.json').read_text())
    pairs = [(m, s) for m in protocol['maps'] for s in protocol['seeds']]
    for mode in protocol['configs']:
        folder = root/mode
        rows = [json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
        assert [(r['map_index'], r['seed']) for r in rows] == pairs
        for (m, s), row in zip(pairs, rows):
            steps = json.loads((folder/f'trace_{m}_{s}.json').read_text())
            assert row['success95'] and len(steps) == row['steps']
            edge = [r['candidate_unique_first_edges'] for r in steps if 'candidate_unique_first_edges' in r]
            if mode.startswith('cf_'):
                assert edge == [r['cf_scored_edges'] for r in steps]
            times = [0.] + [r['time'] for r in steps]
            gains = [row['initial_coverage']] + [r['coverage'] for r in steps]
            yield dict(design=label, mode=mode, map_index=m, seed=s, distance95=row['distance95'],
                       time95=row['time95'], steps=len(steps), redundant_m=row['redundant_distance'],
                       one_edge=edge.count(1) if edge else None, edges_total=sum(edge) if edge else None,
                       mean_base_pmax=np.mean([r['edge_base_pmax'] for r in steps]) if 'edge_base_pmax' in steps[0] else None,
                       time=times, coverage=gains)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('original', type=Path)
    p.add_argument('edge', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    panels = [list(analyze(a.original, 'flow')), list(analyze(a.edge, 'mixture'))]
    with (a.output/'first_edges.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(panels[0][0])[:-2], extrasaction='ignore')
        writer.writeheader()
        for panel in panels:
            writer.writerows(panel)
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), sharey=True, layout='constrained')
    styles = dict(static='#183b5e', rerank='#ad632b', bafm='#b43a51', dare='#6e7781',
                  cf_upper='#775aa7', cf_executed='#5182b9', cf_interval='#e09b23', cf_pairwise='#008473')
    grid = np.arange(0, 1+max(r['time95'] for panel in panels for r in panel))
    for ax, panel, title in zip(axes, panels, ['기본 Flow 후보', '첫 이동에 25% 균등분포 혼합']):
        for mode, color in styles.items():
            subset = [r for r in panel if r['mode']==mode]
            if not subset: continue
            # A decision changes coverage only at scan completion. Hold the final value after stopping.
            curves = [np.take(r['coverage'], np.searchsorted(r['time'],grid,side='right')-1) for r in subset]
            ax.plot(grid, 100*np.mean(curves,axis=0), color=color, label=mode,
                    linestyle='--' if mode=='cf_pairwise' else '-', lw=2 if mode=='cf_pairwise' else 1.4)
        ax.set_title(title, fontproperties=font)
        ax.axhline(95, color='#47596d', alpha=.5, ls=':')
        ax.set(xlim=(0, grid[-1]), ylim=(0, 100), xlabel='Modeled time (s)')
        ax.legend(loc='lower right', frameon=False, ncol=2, fontsize=9)
        ax.grid(alpha=.16)
    axes[0].set_ylabel('Coverage (%)')
    fig.suptitle('6개 지도 × 2개 seed 평균  ·  95% 도달 후에는 마지막 관측값 유지', fontproperties=font)
    fig.savefig(a.output/'coverage_time.png',dpi=140)


if __name__ == '__main__':
    main()
