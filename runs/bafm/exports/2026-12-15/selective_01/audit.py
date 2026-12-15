"""완료된 실험에서 동일한 경로를 따라간 마지막 시점의 실제 관측량을 대조한다."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def matched(source, candidate, indices, seeds):
    for m in indices:
        for seed in seeds:
            def read(policy):
                return json.loads((source/policy/f'trace_{m}_{seed}.json').read_text())
            static, trial = read('static'), read(candidate)
            for r in trial:
                assert r['selective_executed_change'] == (r['selective_reference'] != r['executed_target'])
                if r['selective_new_deferral']:
                    assert r['selective_reference_gain'] < r['selective_threshold']
                    assert r['selective_upper'] <= 16 and not r['fallback']
            change = next((i for i,(s,r) in enumerate(zip(static,trial))
                           if s['executed_target'] != r['executed_target']),None)
            # No attribution after divergence. Before it, seeds, starts, actions
            # and observations must agree. Static actually executed the reference.
            if change is not None:
                assert all(s['coverage']==r['coverage'] and s['gain']==r['gain']
                           for s,r in zip(static[:change],trial[:change]))
                s,r = static[change],trial[change]
                assert s['location_before']==r['location_before'] and r['selective_new_deferral']
                assert s['executed_target']==r['selective_reference'] and not s['fallback']
                assert s['gain'] <= r['selective_upper']+1e-4
            else:
                assert len(static)==len(trial)
            def dry(t):
                return sum(math.dist(r['location_before'], r['executed_target']) for r in t if r['gain']==0.)
            yield dict(map_index=m,seed=seed,first_change=change,
                       reference_gain_m2=static[change]['gain'] if change is not None else None,
                       forecast_m2=trial[change]['selective_reference_gain'] if change is not None else None,
                       upper_m2=trial[change]['selective_upper'] if change is not None else None,
                       new_deferrals=sum(r['selective_new_deferral'] for r in trial),
                       restored=sum(r['selective_restored'] for r in trial),
                       changed=sum(r['selective_executed_change'] for r in trial),
                       static_distance=static[-1]['distance'], candidate_distance=trial[-1]['distance'],
                       saved_m=static[-1]['distance']-trial[-1]['distance'],
                       static_zero_gain_m=dry(static), candidate_zero_gain_m=dry(trial))


def audit(source, output, selection, secondary=False):
    report=json.loads((output/'assessment.json').read_text())
    candidate=selection['candidate']
    assert report['candidate']==candidate or secondary
    assert all(r['success95'] for r in report['episodes'] if r['algorithm'] in ('static',candidate))
    for file,checksum in report['source_sha256'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==checksum
    rows=list(matched(source,candidate,report['maps'],report['seeds']))
    observed=[r['reference_gain_m2'] for r in rows if r['first_change'] is not None]
    filename='geo_first_change.csv' if secondary else 'first_change.csv'
    with (output/filename).open('x',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(source,len(rows),'divergent',len(observed),'zero',observed.count(0.),
          'median',float(np.median(observed)) if observed else None)
    print('totals',{k:round(sum(r[k] for r in rows),3) for k in
          ['new_deferrals','changed','restored','static_zero_gain_m','candidate_zero_gain_m']})
    return {m:float(np.mean([r['saved_m'] for r in rows if r['map_index']==m])) for m in report['maps']}


def plot(output, series, labels, candidate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),width_ratios=(1,1.4),layout='constrained')
    limit=max(10,max(abs(v) for p in series for v in p.values())*1.34)
    for ax,values,title in zip(axes,series,labels):
        print(title,values)
        ys=np.arange(len(values))
        bars=list(values.values())
        ax.barh(ys,bars,color=['#00796b' if v>0 else '#cb6145' for v in bars],height=.6)
        for y,v in zip(ys,bars):
            ax.text(v+np.sign(v or 1)*.025*limit,y,f'{v:+.1f}',va='center',ha='left' if v>=0 else 'right')
        ax.set_yticks(ys,[f'Map {m}' for m in values])
        ax.invert_yaxis()
        ax.set_xlim(-limit,limit)
        ax.axvline(0,color='#293241',lw=1)
        ax.axvline(np.mean(bars),color='#425b81',ls='--',lw=1)
        ax.set_title(f'{title}  ·  평균 {np.mean(bars):+.2f} m',fontproperties=font)
        ax.grid(axis='x',alpha=.15)
        for s in ax.spines.values():s.set_visible(False)
    prefix = f'{candidate}  ·  ' if candidate else ''
    fig.suptitle(f'{prefix}95% coverage까지 Static 대비 단축 거리 (m)   |   두 seed 평균',fontproperties=font,fontsize=16)
    fig.supxlabel('왼쪽은 이동 증가, 오른쪽은 이동 감소  ·  점선은 지도 전체 평균',fontproperties=font)
    fig.savefig(output/'map_savings.png',dpi=155)


def primary_plot(out, plan):
    """확인 실험의 사전 지정 비교와 지도별 편차를 같은 단위로 나타낸다."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    def read_pairs(name):
        with (out/name).open(newline='') as file:
            return [r for r in csv.DictReader(file)
                    if r['algorithm']==plan['primary'] and r['reference']=='bafm']
    summary, = read_pairs('paired_comparisons.csv')
    pairs = read_pairs('paired_episodes.csv')
    data = {(int(r['map_index']),int(r['seed'])): -float(r['distance95_difference']) for r in pairs}
    assert len(pairs)==len(data)==len(plan['maps'])*len(plan['seeds'])
    values = {m:np.mean([data[m,s] for s in plan['seeds']]) for m in plan['maps']}
    mean = -float(summary['distance95_difference'])
    lo, hi = (-float(summary['distance95_difference_ci95_'+side]) for side in ('high','low'))
    assert np.isclose(mean,np.mean(list(values.values())))
    order = sorted(values, key=values.get)
    fig, ax = plt.subplots(figsize=(9.2,6.2),layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e3e9ec')
    ax.axvline(0,color='#263746',lw=1)
    for y,m in enumerate(order):
        val=values[m]
        color='#00796b' if val>0 else '#bf512e' if val<0 else '#77858b'
        ax.barh(y,val,color=color,height=.58)
        ax.text(val+(1.4 if val>=0 else -1.4),y,f'{val:+.1f}' if val else '0',
                va='center',ha='left' if val>=0 else 'right',color=color)
    ax.axhline(-.65,color='#d6dfe6')
    ax.errorbar(mean,-1.6,xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=5,color='#253e67',lw=2)
    ax.text(hi+2,-1.6,f'{mean:+.2f} m   [ {lo:+.2f}, {hi:+.2f} ]',va='center',color='#253e67')
    ax.set_yticks([-1.6,*range(len(order))],['Mean (95% CI)',*[f'Map {m}' for m in order]])
    ax.set_xlim(min(lo,min(values.values()))-13,max(hi+51,max(values.values()))+13)
    ax.set_ylim(-2.5,len(order)-.15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('95% coverage까지 기존 B-AFM 대비 defer_geo의 이동 거리 단축량',
                 fontproperties=font,fontsize=16,pad=16)
    ax.set_xlabel('기존 B-AFM 거리 − defer_geo 거리 (m)     ·     두 seed 평균, 16개 지도 단위 bootstrap',
                  fontproperties=font,fontsize=11,labelpad=10)
    with (out/'primary.png').open('xb') as target:
        fig.savefig(target,dpi=155,format='png')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('validation','evaluation','output'):p.add_argument(name,type=Path)
    p.add_argument('--confirmation',nargs=2,type=Path,metavar=('EVALUATION','REPORT'))
    a=p.parse_args()
    selection=json.loads((a.validation/'selection.json').read_text())
    for file,checksum in selection['implementation_sha256'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==checksum,file
    if a.confirmation:
        src,out=a.confirmation
        plan=json.loads((a.validation/'confirmation.json').read_text())
        assert plan['selection_sha256']==hashlib.sha256((a.validation/'selection.json').read_bytes()).hexdigest()
        assert json.loads((src/'protocol.json').read_text())['maps']==plan['maps']
        selection['candidate']=plan['primary']
        stats=[audit(a.evaluation,a.output,selection,secondary=True), audit(src,out,selection)]
        plot(out,stats,('후보를 선정한 지도','별도 확인 지도'),plan['primary'])
        primary_plot(out,plan)
    else:
        stats=[audit(a.validation/'dev',a.output/'dev',selection),audit(a.evaluation,a.output,selection)]
        plot(a.output,stats,('개발 지도','미사용 지도'),None)
