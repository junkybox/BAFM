"""Finite control of the command law after deterministic route validation.

The KL budget is conditional on the current belief and the sampled suffix
context. It is relative to an explicitly broadened reference. This module does
not assert calibrated reward probabilities, improved return, or robot safety.
No selection after the categorical action draw may change its physical edge.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from parameter import FREE
from bafm.belief import Belief, segment_safe
from bafm.edge_proposal import conditioned_distribution, edge_features
from bafm.reward import score_sequences, utility


@dataclass
class ExecutionDecision:
    target: np.ndarray | None
    executed_index: int | None
    selected_sequence: list | None
    predicted: float | None
    diagnostics: dict
    snapshot_digest: str


def _snapshot(belief, location, info, radius):
    """Content identity, including every belief field used by this decision."""
    digest = hashlib.sha256()

    def array(value):
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            raise ValueError('Object arrays cannot identify an execution snapshot')
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())

    array(info.map)
    array(np.asarray([info.map_origin_x, info.map_origin_y, info.cell_size, radius], dtype=np.float64))
    array(location)
    for field in ('coords', 'features', 'distances', 'segment_components'):
        array(getattr(belief, field))
    digest.update(str(len(belief.paths)).encode())
    for path in belief.paths:
        array(np.asarray(path, dtype=np.float64).reshape(-1, 2))
    for frontier in belief.frontiers:
        digest.update(repr(sorted(frontier)).encode())
        digest.update(b'\0')
    return digest.hexdigest()


def _check_inputs(belief, location, info, radius):
    n = len(belief.features)
    if not math.isfinite(radius) or radius < 0:
        raise ValueError('Execution radius must be finite and nonnegative')
    if np.asarray(location).shape != (2,) or not np.isfinite(location).all():
        raise ValueError('Expected finite robot coordinates [2]')
    metadata = [info.map_origin_x, info.map_origin_y, info.cell_size]
    if not np.isfinite(metadata).all() or info.cell_size <= 0 or np.asarray(info.map).ndim != 2:
        raise ValueError('Invalid observed-map metadata')
    expected = {'features': (n, 8), 'coords': (n, 2),
                'distances': (n+1, n+1), 'segment_components': (n, 5)}
    for name, shape in expected.items():
        a = np.asarray(getattr(belief, name))
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Expected finite belief.{name} with shape {shape}')
    if len(belief.paths) != n or len(belief.frontiers) != n:
        raise ValueError('Belief targets and paths have inconsistent lengths')
    for path in belief.paths:
        a = np.asarray(path)
        if len(path) and (a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all()):
            raise ValueError('Paths must contain finite coordinates [length,2]')


def _safety_map(belief, location, info, radius):
    """Enumerate safe_target's target-level map with shared segment checks.

    A target whose whole route is valid maps to itself. Every invalid target
    maps to the same nearest valid target, as in safe_target's fallback ordering.
    Empty routes are invalid. If none is valid, every target maps to STOP.
    """
    clearance = None
    if radius > 0:
        clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1] * info.cell_size
    cache = {}
    valid = []
    for path in belief.paths:
        safe = bool(len(path))
        for start, end in zip([location]+list(path[:-1]), path):
            # Directed keys reproduce segment_safe even for numerical corner
            # cases where its dense rasterization could depend on direction.
            key = (tuple(start), tuple(end))
            if key not in cache:
                cache[key] = segment_safe(start, end, info, radius, clearance)
            if not cache[key]:
                safe = False
                break
        valid.append(safe)
    nearest = next((int(i) for i in np.argsort(belief.distances[0, 1:]) if valid[int(i)]), None)
    mapping = [i if good else nearest for i, good in enumerate(valid)]
    return mapping, valid, len(cache)


def _safe_view(belief, valid_indices):
    """Suffixes only name targets whose complete current route was validated."""
    indices = np.asarray(valid_indices, dtype=np.int64)
    graph_indices = np.concatenate(([0], indices+1))
    return Belief(np.asarray(belief.features)[indices], np.asarray(belief.coords)[indices],
                  np.asarray(belief.distances)[np.ix_(graph_indices, graph_indices)],
                  [belief.paths[i] for i in indices], [belief.frontiers[i] for i in indices],
                  np.asarray(belief.segment_components)[indices])


def _kl(probability, log_reference):
    positive = probability > 0
    return float((probability[positive] *
                  (probability[positive].log()-log_reference[positive])).sum().clamp_min(0.))


def _predictions(mean, std, count, device):
    if mean.shape != (count,) or std.shape != (count,) or mean.device != device or std.device != device:
        raise ValueError('Reward predictions must have shape [count] on the policy device')
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError('Reward predictions must be finite with nonnegative uncertainty')


@torch.no_grad()
def plan_execution(policy, belief, reward, cfg, location, info, generator):
    """Return one command sampled from its logged, safety-pushed-forward law.

    The caller must call validate_execution immediately before executing and
    stop/replan on False, never silently substitute or rejection-resample.
    """
    radius = float(cfg['radius'])
    _check_inputs(belief, location, info, radius)
    snapshot = _snapshot(belief, location, info, radius)
    mapping, valid, checks = _safety_map(belief, location, info, radius)
    n = len(valid)
    valid_indices = [i for i, good in enumerate(valid) if good]
    common = dict(execution_snapshot=snapshot, execution_safe_target_map=mapping,
                  execution_valid_targets=valid_indices, execution_segment_checks=checks,
                  execution_fallback_target_count=n-len(valid_indices),
                  execution_reward_ready=bool(reward.ready),
                  execution_suffix_pool='safe_targets_only',
                  execution_probability_conditioning='belief_and_sampled_suffix_context')
    if not valid_indices:
        diagnostics = dict(common, execution_stop=True, execution_actions=[None],
                           execution_reference_probs=[1.], execution_action_probs=[1.],
                           execution_base_probs=[1.], execution_base_log_probs=[0.],
                           execution_kl=0., execution_kl_to_base=0.,
                           execution_kl_enabled=False, execution_conditioning_active=False,
                           execution_fallback_base_mass=1. if n else 0.,
                           execution_selected_probability=1., execution_selected_action=None,
                           execution_selected_log_probability=0.,
                           execution_selected_class=0, execution_tail_values=[0.],
                           execution_candidate_count=0, execution_candidate_class_coverage=0.,
                           execution_candidate_class_counts=[0], execution_candidate_groups=[],
                           execution_candidate_sequences=[], execution_candidate_means=[],
                           execution_candidate_stds=[],
                           execution_singleton_sequence=False, execution_effective_tilt=0.,
                           execution_reward_threshold=None)
        return ExecutionDecision(None, None, None, None, diagnostics, snapshot)

    count, horizon = int(cfg['candidates']), int(cfg['horizon'])
    epsilon = float(cfg['edge_mixture'])
    tilt, budget = float(cfg['edge_tilt']), float(cfg['edge_kl'])
    tail_clip = float(cfg.get('execution_tail_clip', 5.))
    tail_weight = float(cfg.get('execution_tail_weight', 1.))
    quantile = float(cfg['quantile'])
    if count < 1 or horizon < 1 or not all(math.isfinite(v) for v in
            (epsilon, tilt, budget, tail_clip, tail_weight, quantile)):
        raise ValueError('Invalid execution-control configuration')
    if not 0 <= epsilon <= 1 or min(tilt, budget, tail_clip, tail_weight) < 0 or not 0 <= quantile <= 1:
        raise ValueError('Invalid mixture, tilt, KL, tail or quantile parameter')
    parameter = next(policy.parameters())
    device, dtype = parameter.device, parameter.dtype
    features = torch.as_tensor(belief.features, device=device, dtype=dtype)
    encoded = policy.encode(features[None])
    used = torch.zeros(1, n, dtype=torch.bool, device=device)
    logits = policy.logits(encoded, policy.start[None], used)[0].to(torch.float64)
    if logits.shape != (n,) or not torch.isfinite(logits).all():
        raise ValueError('Policy root logits must be finite [frontier]')
    log_first = logits-torch.logsumexp(logits, 0)
    if not torch.isfinite(log_first).all():
        raise ValueError('Policy root log probabilities overflowed')
    invalid = torch.tensor([not good for good in valid], device=device)
    fallback_mass = float(torch.logsumexp(log_first[invalid], 0).exp()) if invalid.any() else 0.
    actions = sorted({tuple(belief.paths[i][0]) for i in valid_indices})
    action_lookup = {action: k for k, action in enumerate(actions)}
    target_groups = [action_lookup[tuple(belief.paths[i][0])] for i in mapping]
    k = len(actions)
    group_tensor = torch.tensor(target_groups, device=device)
    log_base = torch.stack([torch.logsumexp(log_first[group_tensor == group], 0) for group in range(k)])
    log_base -= torch.logsumexp(log_base, 0)
    base = log_base.exp()
    reference = (1-epsilon)*base + epsilon/k
    reference /= reference.sum()
    if (reference <= 0).any():
        raise ValueError('Reference support underflowed; use a positive edge_mixture')

    view = _safe_view(belief, valid_indices)
    safe_features = torch.as_tensor(view.features, device=device, dtype=dtype)
    local_groups = torch.tensor([action_lookup[tuple(path[0])] for path in view.paths], device=device)
    members = [torch.nonzero(local_groups == group, as_tuple=True)[0] for group in range(k)]
    representatives = torch.stack([indices[0] for indices in members])
    global_indices = torch.tensor(valid_indices, device=device)
    x = torch.as_tensor(edge_features(view), device=device)
    components = torch.as_tensor(view.segment_components, device=device)
    prior = utility(components, cfg['weights'])
    cost = components[:, 0]*cfg['weights'][0]-prior
    immediate_mean, immediate_std = reward.predict(x[representatives], prior[representatives], cost[representatives])
    _predictions(immediate_mean, immediate_std, k, device)

    # Reserve coverage before allocating extra slots. The categorical action
    # draw is separate and occurs only after these auxiliary suffix samples.
    if k <= count:
        candidate_groups = torch.arange(k, device=device)
        if count > k:
            extra = torch.multinomial(reference, count-k, replacement=True, generator=generator)
            candidate_groups = torch.cat([candidate_groups, extra])
    else:
        candidate_groups = torch.multinomial(reference, count, replacement=False, generator=generator)
    first = torch.empty(count, dtype=torch.long, device=device)
    for group, indices in enumerate(members):
        slots = torch.nonzero(candidate_groups == group, as_tuple=True)[0]
        if len(slots):
            conditional = logits[global_indices[indices]].softmax(0)
            choices = torch.multinomial(conditional, len(slots), replacement=True, generator=generator)
            first[slots] = indices[choices]
    sequences = policy.sample(safe_features, count, horizon, generator=generator, first=first)
    if sequences.ndim != 2 or sequences.shape[0] != count or sequences.shape[1] < 1 or sequences.dtype != torch.long:
        raise ValueError('Policy returned invalid conditional sequences')
    if sequences.device != device or ((sequences < 0) | (sequences >= len(valid_indices))).any():
        raise ValueError('Conditional sequences have invalid indices/device')
    if not torch.equal(sequences[:, 0], first):
        raise ValueError('Policy did not preserve forced first targets')
    score_cfg = dict(cfg, edge_proposal=True)
    means, stds = score_sequences(view, sequences, reward, score_cfg)
    _predictions(means, stds, count, device)
    residuals = means.to(torch.float64)-immediate_mean[candidate_groups].to(torch.float64)
    tails = torch.zeros(k, dtype=torch.float64, device=device)
    class_counts = torch.bincount(candidate_groups, minlength=k)
    for group in range(k):
        if class_counts[group]:
            tails[group] = residuals[candidate_groups == group].mean().clamp(-tail_clip, tail_clip)*tail_weight
    event_mean = immediate_mean.to(torch.float64)+tails
    if not torch.isfinite(event_mean).all():
        raise ValueError('Non-finite class utility')
    proposal = reference.clone()
    actual_tilt, divergence, threshold = 0., 0., None
    active = cfg['mode'] == 'bafm' and bool(reward.ready)
    if active:
        tau = torch.quantile(event_mean, quantile)
        event = .5*torch.erfc((tau-event_mean)/(immediate_std.to(torch.float64).clamp_min(.1)*math.sqrt(2.)))
        limit = budget if cfg.get('execution_kl', True) else math.inf
        proposal, divergence, actual_tilt = conditioned_distribution(reference, event, tilt, limit)
        threshold = float(tau)
    if not torch.isfinite(proposal).all() or (proposal < 0).any() or not torch.isclose(proposal.sum(), proposal.new_tensor(1.)):
        raise ValueError('Invalid final categorical action law')
    selected = int(torch.multinomial(proposal, 1, generator=generator))
    canonical_local = int(representatives[selected])
    canonical_global = valid_indices[canonical_local]
    slots = torch.nonzero(candidate_groups == selected, as_tuple=True)[0]
    singleton = not len(slots)
    if singleton:
        selected_sequence = [np.asarray(belief.coords[canonical_global]).tolist()]
        predicted = float(immediate_mean[selected])
        selected_slot = None
    else:
        scores = means-cfg['reward_lcb']*stds
        selected_slot = int(slots[scores[slots].argmax()])
        global_sequence = global_indices[sequences[selected_slot]].cpu().numpy()
        selected_sequence = np.asarray(belief.coords)[global_sequence].tolist()
        predicted = float(means[selected_slot])
    target = np.asarray(actions[selected], dtype=np.float64).copy()
    diagnostics = dict(common, execution_stop=False,
        execution_actions=[list(map(float, action)) for action in actions],
        execution_reference_probs=reference.cpu().tolist(), execution_action_probs=proposal.cpu().tolist(),
        execution_base_probs=base.cpu().tolist(), execution_base_log_probs=log_base.cpu().tolist(),
        execution_fallback_base_mass=fallback_mass,
        execution_kl=divergence, execution_kl_to_base=_kl(proposal, log_base),
        execution_kl_enabled=bool(cfg.get('execution_kl', True)), execution_conditioning_active=active,
        execution_selected_probability=float(proposal[selected]), execution_selected_action=target.tolist(),
        execution_selected_log_probability=float(proposal[selected].log()),
        execution_selected_class=selected, execution_selected_candidate=selected_slot,
        execution_tail_values=tails.cpu().tolist(), execution_event_means=event_mean.cpu().tolist(),
        execution_immediate_mean=immediate_mean.cpu().tolist(), execution_immediate_std=immediate_std.cpu().tolist(),
        execution_uncertainty_scope='immediate_only; suffix proxy uncertainty is not calibrated',
        execution_candidate_count=count, execution_candidate_class_coverage=float((class_counts > 0).sum())/k,
        execution_candidate_class_counts=class_counts.cpu().tolist(),
        execution_candidate_groups=candidate_groups.cpu().tolist(), execution_singleton_sequence=singleton,
        execution_candidate_sequences=global_indices[sequences].cpu().tolist(),
        execution_candidate_means=means.cpu().tolist(), execution_candidate_stds=stds.cpu().tolist(),
        execution_effective_tilt=actual_tilt, execution_reward_threshold=threshold)
    return ExecutionDecision(target, canonical_global, selected_sequence, predicted, diagnostics, snapshot)


def validate_execution(decision, belief, location, info, radius):
    """Reject changed snapshots or inconsistent commands; never fall back.

    This is a content check, not an atomic map lock. Its execution-law statement
    requires the checked observed belief to remain unchanged until dispatch.
    """
    try:
        _check_inputs(belief, location, info, float(radius))
        if _snapshot(belief, location, info, float(radius)) != decision.snapshot_digest:
            return False
        diagnostics = decision.diagnostics
        selected = diagnostics['execution_selected_class']
        actions = diagnostics['execution_actions']
        probabilities = np.asarray(diagnostics['execution_action_probs'], dtype=np.float64)
        if not isinstance(selected, (int, np.integer)) or not 0 <= selected < len(actions):
            return False
        if probabilities.shape != (len(actions),) or not np.isfinite(probabilities).all():
            return False
        if (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1., rtol=1e-12, atol=1e-12):
            return False
        selected_probability = float(diagnostics['execution_selected_probability'])
        if not math.isfinite(selected_probability) or selected_probability <= 0:
            return False
        if not math.isclose(selected_probability, float(probabilities[selected]), rel_tol=1e-12, abs_tol=0.):
            return False
        logged_target = diagnostics['execution_selected_action']
        if decision.target is None:
            if decision.executed_index is not None or logged_target is not None or actions[selected] is not None:
                return False
            _, valid, _ = _safety_map(belief, location, info, float(radius))
            return not any(valid)
        index = decision.executed_index
        if index is None or not 0 <= index < len(belief.paths):
            return False
        if logged_target is None or not np.array_equal(decision.target, logged_target):
            return False
        if not np.array_equal(decision.target, actions[selected]):
            return False
        path = belief.paths[index]
        if not path or not np.array_equal(decision.target, path[0]):
            return False
        clearance = None
        if radius > 0:
            clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1] * info.cell_size
        return all(segment_safe(start, end, info, radius, clearance)
                   for start, end in zip([location]+list(path[:-1]), path))
    except (ValueError, TypeError, AttributeError, IndexError, KeyError):
        return False
