import json
import math
from bafm.coverage import coverage_target
from bafm.paths import project_path

CF_MODES = ('cf_upper', 'cf_executed', 'cf_interval', 'cf_pairwise')
SELECTIVE_MODES = ('selective', 'transit', 'local_gain', 'defer', 'defer_upper', 'defer_bounded', 'defer_geo')

DEFAULT = dict(predictor_dir=None, execution_control=False, execution_kl=True,
               execution_tail_weight=1., execution_tail_clip=5.,
               decision_gate=False, gate_sigma=1., gate_margin=0.,
               frontier_completion=False, edge_proposal=False, edge_mixture=.25, edge_tilt=2., edge_kl=.2,
               coverage_target=.95, mode='bafm', horizon=4, candidates=16, max_frontiers=48, hidden=64,
               belief=True, uncertainty=True, regularization=.2, seed=0, device='cpu',
               radius=.2, speed=1., weights=[.01, .1, .01, .1, .1], discount=.5,
               frontier_area=2.56, adapt_frequency=16, adapt_samples=64, adapt_steps=3,
               adapt_lr=.0003, min_feedback=16, replay_size=512, quantile=.75,
               weight_clip=10., min_ess=.25, max_log_change=.5, rollback_window=16,
               rollback_drop=1., max_steps=256, reward_lcb=1., torch_threads=1, rerank_extra_samples=0, route_cost=0., gain_only=False)


def load(path=None):
    cfg = dict(DEFAULT)
    if path:
        with project_path(path).open() as f:
            updates = json.load(f)
        if set(updates)-set(cfg):
            raise ValueError(f'Unknown config keys: {set(updates)-set(cfg)}')
        cfg.update(updates)
    for key in ('horizon', 'candidates', 'max_frontiers', 'adapt_frequency', 'adapt_samples', 'adapt_steps', 'min_feedback', 'replay_size', 'max_steps', 'rollback_window'):
        if cfg[key] < 1:
            raise ValueError(f'{key} must be positive')
    if cfg['route_cost'] < 0:
        raise ValueError('route_cost must be nonnegative')
    if cfg['frontier_completion'] and cfg['route_cost'] != 1.:
        raise ValueError('frontier_completion requires full route_cost=1')
    if not 0 < cfg['edge_mixture'] <= 1 or cfg['edge_tilt'] < 0 or cfg['edge_kl'] < 0:
        raise ValueError('Invalid edge proposal configuration')
    if cfg['decision_gate'] and (not cfg['edge_proposal'] or cfg['candidates'] < 2):
        raise ValueError('decision_gate requires edge_proposal and at least two candidates')
    if cfg['gate_sigma'] < 0 or cfg['gate_margin'] < 0:
        raise ValueError('Gate margins must be nonnegative')
    for key in ('execution_tail_weight', 'execution_tail_clip'):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if cfg['execution_control']:
        if not cfg['edge_proposal'] or cfg['decision_gate']:
            raise ValueError('execution_control requires edge_proposal and disables the post-sampling decision gate')
        if cfg['mode'] not in ('static', 'rerank', 'bafm') or cfg['rerank_extra_samples']:
            raise ValueError('execution_control requires a supported mode and a fixed candidate budget')
    if cfg['speed'] <= 0 or cfg['radius'] < 0 or len(cfg['weights']) != 5:
        raise ValueError('Invalid speed, radius or utility weights')
    if not 0 <= cfg['quantile'] <= 1 or not 0 < cfg['min_ess'] <= 1:
        raise ValueError('Invalid weighting configuration')
    if cfg['mode'] in SELECTIVE_MODES:
        if (cfg['edge_proposal'] or cfg['rerank_extra_samples'] or cfg['decision_gate']
                or cfg['execution_control'] or cfg['candidates'] < 2):
            raise ValueError('Selective planning needs a reserved reference and a fixed proposal budget')
        if cfg['mode'].startswith('defer') and cfg['candidates'] < 3:
            raise ValueError('Deferral requires a reference and two conditional proposal slots')
        if (cfg['mode'] not in ('transit', 'defer_upper', 'defer_geo')) != bool(cfg['predictor_dir']):
            raise ValueError('Only learned selective modes require the interval predictor')
    elif cfg['mode'] in CF_MODES:
        if cfg['rerank_extra_samples'] or cfg['decision_gate']:
            raise ValueError('Frozen gain evaluation requires a fixed candidate budget without a decision gate')
        if (cfg['mode'] != 'cf_upper') != bool(cfg['predictor_dir']):
            raise ValueError('Only learned cf modes require predictor_dir')
    elif cfg['mode'] not in ('classical', 'static', 'rerank', 'online', 'bafm', 'dare'):
        raise ValueError('Invalid policy mode')
    elif cfg['predictor_dir'] is not None:
        raise ValueError('predictor_dir requires a learned cf mode')
    cfg['coverage_target'] = coverage_target(cfg['coverage_target'])
    return cfg
