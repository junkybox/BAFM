"""Conservative immediate-advantage gate around a retained reference candidate.

This is a heuristic using the reward model's predictive uncertainty, not a formal
safe-policy-improvement guarantee. The square-root sum of variances treats errors
on different executed edges as independent; shared-model errors may violate that
assumption. Unexecuted candidates receive predictions, never observed labels.
"""
import math

import torch

from bafm.edge_proposal import edge_features
from bafm.reward import utility


@torch.no_grad()
def choose_with_gate(belief, sequences, mean, std, reward, cfg, reference_index=0):
    """Select the highest sequence LCB among eligible immediate actions.

    Before validated feedback is ready, retain the reference exactly. Afterwards,
    a different first edge must have predicted immediate advantage strictly above
    margin + sigma*sqrt(var_candidate + var_reference). Aliases of the reference
    edge are always eligible because they execute the same action.
    """
    if sequences.ndim != 2 or sequences.shape[0] == 0 or sequences.shape[1] == 0:
        raise ValueError('Expected nonempty [candidate, horizon] sequences')
    if sequences.dtype != torch.long:
        raise ValueError('Sequences must contain long integer frontier indices')
    count = sequences.shape[0]
    if mean.shape != (count,) or std.shape != (count,):
        raise ValueError('Sequence score mean/std must have shape [candidate]')
    if mean.device != sequences.device or std.device != sequences.device:
        raise ValueError('Scores and sequences must use the same device')
    if not 0 <= reference_index < count:
        raise ValueError('Invalid reference candidate index')
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError('Sequence score predictions must be finite with nonnegative std')
    sigma, margin = float(cfg.get('gate_sigma', 1.)), float(cfg.get('gate_margin', 0.))
    if not math.isfinite(sigma) or not math.isfinite(margin) or sigma < 0 or margin < 0:
        raise ValueError('Gate sigma and margin must be finite and nonnegative')
    first = sequences[:, 0]
    if ((first < 0) | (first >= len(belief.paths))).any():
        raise ValueError('Invalid first frontier index')
    edges = []
    for index in first.cpu().tolist():
        if not belief.paths[index]:
            raise ValueError('A selected frontier has no executable edge')
        edges.append(tuple(float(v) for v in belief.paths[index][0]))
    reference_edge = edges[reference_index]
    same = torch.tensor([edge == reference_edge for edge in edges], device=sequences.device)
    sequence_lcb = mean - cfg['reward_lcb']*std
    raw_winner = int(sequence_lcb.argmax())
    enabled = bool(cfg.get('decision_gate', True))
    ready = bool(reward.ready)
    eligible = same.clone()
    advantage = lower_advantage = None
    if not enabled:
        eligible[:] = True
        selected = raw_winner
    elif not ready:
        selected = reference_index
    else:
        x = torch.as_tensor(edge_features(belief), device=sequences.device)[first]
        comp = torch.as_tensor(belief.segment_components, device=sequences.device)[first]
        prior = utility(comp, cfg['weights'])
        cost = comp[:, 0]*cfg['weights'][0]-prior
        immediate_mean, immediate_std = reward.predict(x, prior, cost)
        if immediate_mean.shape != (count,) or immediate_std.shape != (count,):
            raise ValueError('Immediate reward predictions must have shape [candidate]')
        if immediate_mean.device != sequences.device or immediate_std.device != sequences.device:
            raise ValueError('Immediate reward predictions must use the sequence device')
        if not torch.isfinite(immediate_mean).all() or not torch.isfinite(immediate_std).all() or (immediate_std < 0).any():
            raise ValueError('Immediate reward predictions must be finite with nonnegative std')
        advantage = immediate_mean - immediate_mean[reference_index]
        uncertainty = (immediate_std.square()+immediate_std[reference_index].square()).sqrt()
        # Same physical action has exactly zero advantage and no difference noise.
        advantage = torch.where(same, torch.zeros_like(advantage), advantage)
        uncertainty = torch.where(same, torch.zeros_like(uncertainty), uncertainty)
        lower_advantage = advantage-sigma*uncertainty
        eligible = same | (lower_advantage > margin)
        selected = int(sequence_lcb.masked_fill(~eligible, -torch.inf).argmax())
    diagnostics = dict(
        gate_enabled=enabled, gate_ready=ready,
        gate_eligible_edges=len({edge for i, edge in enumerate(edges) if bool(eligible[i])}),
        gate_rejected_candidate_count=int((~eligible).sum()),
        gate_override=edges[selected] != reference_edge,
        gate_reference_edge=list(reference_edge), gate_selected_edge=list(edges[selected]),
        gate_reference_index=int(reference_index), gate_selected_index=selected,
        gate_raw_winner_index=raw_winner,
        gate_blocked_raw_winner=not bool(eligible[raw_winner]),
        gate_predicted_advantage=float(advantage[selected]) if advantage is not None else None,
        gate_predicted_advantage_lcb=float(lower_advantage[selected]) if lower_advantage is not None else None,
        gate_raw_predicted_advantage=float(advantage[raw_winner]) if advantage is not None else None,
        gate_raw_predicted_advantage_lcb=float(lower_advantage[raw_winner]) if lower_advantage is not None else None)
    return selected, diagnostics
