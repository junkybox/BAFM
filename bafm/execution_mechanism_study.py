"""Exact synthetic audit of proposal KL versus executable-action KL.

This is an analytic Bernoulli counterexample, not a simulator experiment or a
robotics performance result. Artifacts deliberately contain no coverage metrics.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from bafm.edge_proposal import conditioned_distribution
from bafm.paths import PROJECT_ROOT, project_path, validate_output


def bernoulli_kl(q, p):
    """KL(Bernoulli(q) || Bernoulli(p)), including deterministic limits."""
    if not (0 <= q <= 1 and 0 <= p <= 1):
        raise ValueError('Bernoulli probabilities must be in [0,1]')
    answer = 0.
    for a, b in ((q, p), (1-q, 1-p)):
        if a:
            if not b:
                return math.inf
            answer += a*math.log(a/b)
    return max(0., answer)


def best_of_n_probability(probability, count):
    if not 0 < probability < 1 or not isinstance(count, int) or count < 1:
        raise ValueError('Expected interior probability and positive integer count')
    return -math.expm1(count*math.log1p(-probability))


def study(reference=.01, proposal=.05, budget=.2, candidates=(1, 4, 16, 64)):
    if not 0 < reference < proposal < 1:
        raise ValueError('Expected 0 < reference < proposal < 1')
    if not math.isfinite(budget) or budget < 0:
        raise ValueError('KL budget must be finite and nonnegative')
    counts = list(candidates)
    if not counts or len(set(counts)) != len(counts):
        raise ValueError('Candidate counts must be nonempty and unique')
    base = torch.tensor([1-reference, reference], dtype=torch.float64)
    target = torch.tensor([1-proposal, proposal], dtype=torch.float64)
    # An event likelihood with maximum one yields exactly the desired target
    # before a KL-budget backoff; the common scale cancels on normalization.
    event = target/base
    event /= event.max()
    direct, direct_kl, strength = conditioned_distribution(base, event, 1., budget)
    direct_probability = float(direct[1])
    proposal_kl = bernoulli_kl(proposal, reference)
    rows = []
    for count in counts:
        p_best = best_of_n_probability(reference, count)
        q_best = best_of_n_probability(proposal, count)
        rows.append(dict(candidates=count, reference_probability=reference,
                         proposal_probability=proposal, proposal_kl=proposal_kl,
                         best_of_n_reference_probability=p_best,
                         best_of_n_adapted_probability=q_best,
                         best_of_n_execution_kl=bernoulli_kl(q_best, p_best),
                         iid_joint_kl_bound=count*proposal_kl,
                         direct_reference_probability=reference,
                         direct_execution_probability=direct_probability,
                         direct_execution_kl=direct_kl, kl_budget=budget,
                         direct_effective_tilt=strength))
    return rows


def write_report(output, rows):
    validate_output(output)
    output = project_path(output)
    output.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sources = [Path(__file__).resolve(), PROJECT_ROOT/'bafm/edge_proposal.py']
    hashes = {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    payload = dict(study_type='exact_synthetic_bernoulli_counterexample',
                   created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                   timezone='Asia/Seoul', simulator_episodes=0, training_epochs=0,
                   performance_superiority_established=False,
                   probability_order=['low_utility_action', 'high_utility_action'],
                   source_sha256=hashes, rows=rows,
                   assumptions=['Two fixed actions and an identical fixed utility ordering.',
                                'N independent proposals; best-of-N chooses the high action if present.',
                                'Both reference and adapted laws undergo the same best-of-N mapping.',
                                'Direct execution samples one projected categorical law; N is irrelevant here.',
                                'No learned reward, changing belief, safety map, or trajectory rollout is modeled.'])
    (output/'mechanism.json').write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    with (output/'mechanism.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    xs = [r['candidates'] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, [r['best_of_n_execution_kl'] for r in rows], 'o-', label='Best-of-N execution KL')
    ax.plot(xs, [r['direct_execution_kl'] for r in rows], 's-', label='Direct categorical execution KL')
    ax.axhline(rows[0]['kl_budget'], color='black', linestyle='--', label='Per-decision KL budget')
    ax.set(xscale='log', xlabel='Candidate count N', ylabel='KL divergence (nats)',
           title='Exact synthetic counterexample: proposal vs. execution')
    ax.set_xticks(xs, [str(n) for n in xs]); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(output/'execution_kl.png', dpi=180); plt.close(fig)
    lines = ['# execution distribution mechanism 검증', '',
             '**이 결과는 exact synthetic counterexample이며 robot simulator 성능 실험이 아닙니다.**',
             'training/evaluation episode는 실행하지 않았으며 coverage, 이동거리 또는 성능 우위를 주장하지 않습니다.', '',
             '두 action 중 utility가 높은 action의 reference probability를 p, proposal probability를 q로 둡니다. '
             'N개의 independent sample 중 하나라도 높은 action이면 해당 action을 선택하는 best-of-N rule을 적용합니다.', '',
             '`P_N = 1-(1-p)^N`, `Q_N = 1-(1-q)^N`이므로 reference와 adapted distribution 모두에 '
             '동일한 selection rule을 적용한 실제 execution KL은 `KL(Bernoulli(Q_N) || Bernoulli(P_N))`입니다. '
             'proposal KL 자체가 execution KL budget을 보장하지 않으며, 일반적인 data-processing bound는 '
             '`KL(execution_q || execution_p) ≤ N × KL(proposal_q || proposal_p)`입니다.', '',
             'direct categorical control은 같은 reference에 event likelihood를 곱하고 KL budget 안에서 '
             'tilt를 조정한 distribution에서 한 번 sampling합니다. 이 synthetic example에는 candidate-dependent '
             'tail score가 없으므로 direct execution law는 N과 무관합니다. 실제 controller의 safety mapping, '
             'candidate bank, stale belief 검증은 별도 unit/integration test 대상입니다.', '',
             '| N | proposal KL | best-of-N execution KL | direct execution KL | budget |',
             '|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['candidates']} | {row['proposal_kl']:.8f} | {row['best_of_n_execution_kl']:.8f} | {row['direct_execution_kl']:.8f} | {row['kl_budget']:.4f} |")
    p, q = rows[0]['reference_probability'], rows[0]['proposal_probability']
    lines += ['', '![execution KL 비교](execution_kl.png)', '',
              '재현 명령은 새 output directory를 사용합니다:', '', '```bash',
              '/home3/mjk/anaconda3/envs/env_dare/bin/python -m bafm.execution_mechanism_study \\',
              f'  --reference {p:g} --proposal {q:g} --kl-budget {rows[0]["kl_budget"]:g} \\',
              '  --candidates '+' '.join(str(n) for n in xs)+' \\',
              '  --output runs/bafm/validation/YYYY-MM-DD/execution_mechanism_02', '```', '',
              '원본 source SHA256과 exact probabilities는 [mechanism.json](mechanism.json), '
              '표 데이터는 [mechanism.csv](mechanism.csv)에 저장했습니다. '
              'trajectory가 없는 analytic study이므로 GIF는 생성하지 않습니다. simulator evaluation에서는 GIF를 별도로 저장해야 합니다.', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference', type=float, default=.01)
    parser.add_argument('--proposal', type=float, default=.05)
    parser.add_argument('--kl-budget', type=float, default=.2)
    parser.add_argument('--candidates', type=int, nargs='+', default=[1, 4, 16, 64])
    args = parser.parse_args()
    rows = study(args.reference, args.proposal, args.kl_budget, args.candidates)
    output = write_report(args.output, rows)
    print(json.dumps({'output':str(output), 'study_type':'exact_synthetic_counterexample',
                      'simulator_episodes':0, 'rows':len(rows)}))


if __name__ == '__main__':
    main()
