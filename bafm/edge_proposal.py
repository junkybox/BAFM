"""Feedback-conditioned first-edge proposals with an exact finite-state KL bound.

The reference mixes the checkpoint's first-reveal edge marginal with a uniform
distribution over feasible next edges. Conditioning uses predicted *immediate*
reward events, not observed rewards for unexecuted plans. The event probabilities
inherit the reward model's calibration assumptions; this is not full-tour CbAS.
"""
import numpy as np
import torch

def edge_features(belief):
    """Return immediate-action features, removing remote frontier identity.

    Policy features remain unchanged. Remote targets that induce the same next
    checked graph edge receive the same reward features and observed labels.
    """
    features = np.array(belief.features, dtype=np.float32, copy=True)
    if not len(features):
        return features.reshape(0, 8)
    root = np.asarray(belief.coords[0], dtype=np.float64) - 100.*features[0, :2]
    for i, path in enumerate(belief.paths):
        if not path:
            raise ValueError('Every frontier must have an executable first edge')
        features[i, :2] = (np.asarray(path[0])-root)/100.
        features[i, 3] = belief.segment_components[i, 1]/100.
        features[i, 6] = 0.
    return features


def _entropy(probability):
    return float(-(probability * probability.clamp_min(torch.finfo(probability.dtype).tiny).log()).sum())


def conditioned_distribution(reference, event_probability, tilt, max_kl):
    """q ∝ reference * event_probability**tilt, with backoff to a KL budget.

    KL(q||reference) is monotone in nonnegative tilt for a fixed event vector,
    allowing binary search. Zero tilt/budget returns the reference exactly.
    """
    if tilt < 0 or max_kl < 0:
        raise ValueError('tilt and KL budget must be nonnegative')
    if tilt == 0 or max_kl == 0:
        return reference.clone(), 0., 0.
    positive = reference > 0
    log_ref = reference.log()
    log_event = event_probability.clamp_min(1e-12).log()

    def evaluate(strength):
        logits = log_ref + strength*log_event
        log_q = logits - torch.logsumexp(logits, 0)
        q = log_q.exp()
        divergence = (q[positive]*(log_q[positive]-log_ref[positive])).sum().clamp_min(0.)
        return q, float(divergence)

    q, kl = evaluate(tilt)
    if kl <= max_kl:
        return q, kl, float(tilt)
    low, high = 0., float(tilt)
    q, kl = reference.clone(), 0.
    for _ in range(20):
        middle = (low+high)*.5
        candidate, candidate_kl = evaluate(middle)
        if candidate_kl <= max_kl:
            low = middle
            q, kl = candidate, candidate_kl
        else:
            high = middle
    return q, kl, low


@torch.no_grad()
def sample_edges(policy, belief, reward, cfg, count, generator):
    """Sample first edges, then generate frontier suffixes with the flow policy."""
    from bafm.reward import utility

    if count < 1 or not len(belief.features):
        raise ValueError('Expected positive candidate count and at least one frontier')
    epsilon = cfg['edge_mixture']
    if not 0 <= epsilon <= 1:
        raise ValueError('edge_mixture must be in [0,1]')
    device = next(policy.parameters()).device
    features = torch.as_tensor(belief.features, device=device)
    keys = sorted({tuple(path[0]) for path in belief.paths})
    lookup = {key: i for i, key in enumerate(keys)}
    groups = torch.tensor([lookup[tuple(path[0])] for path in belief.paths], device=device)
    members = [torch.nonzero(groups == i, as_tuple=True)[0] for i in range(len(keys))]
    representatives = torch.stack([m[0] for m in members])
    encoded = policy.encode(features[None])
    used = torch.zeros(1, len(features), dtype=torch.bool, device=device)
    logits = policy.logits(encoded, policy.start[None], used)[0]
    if not torch.isfinite(logits).all():
        raise ValueError('Non-finite policy root logits')
    root_probability = logits.softmax(-1)
    base_edge = torch.zeros(len(keys), device=device, dtype=logits.dtype)
    base_edge.scatter_add_(0, groups, root_probability)
    reference = (1-epsilon)*base_edge + epsilon/len(keys)
    reference = reference/reference.sum()
    # Double precision avoids noisy KL decisions near a small configured bound.
    reference = reference.to(torch.float64)
    proposal, divergence, tilt = reference, 0., 0.
    tau = None
    if cfg['mode'] == 'bafm' and reward.ready:
        x = torch.as_tensor(edge_features(belief), device=device)[representatives]
        comp = torch.as_tensor(belief.segment_components, device=device)[representatives]
        prior = utility(comp, cfg['weights'])
        cost = comp[:, 0]*cfg['weights'][0]-prior
        mean, std = reward.predict(x, prior, cost)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError('Non-finite reward prediction')
        threshold = torch.quantile(mean, cfg['quantile'])
        event = .5*torch.erfc((threshold-mean)/(std.clamp_min(.1)*2**.5))
        proposal, divergence, tilt = conditioned_distribution(
            reference, event.to(torch.float64), cfg['edge_tilt'], cfg['edge_kl'])
        tau = float(threshold)
    chosen_groups = torch.multinomial(proposal, count, replacement=True, generator=generator)
    first = torch.empty(count, dtype=torch.long, device=device)
    # Conditional logits within each group preserve distinctions between remote
    # frontier targets, even when that group's global softmax mass underflows.
    for group_id, indices in enumerate(members):
        slots = torch.nonzero(chosen_groups == group_id, as_tuple=True)[0]
        if len(slots):
            choice = torch.multinomial(logits[indices].softmax(0), len(slots),
                                       replacement=True, generator=generator)
            first[slots] = indices[choice]
    sequences = policy.sample(features, count, cfg['horizon'], generator=generator, first=first)
    diagnostics = dict(edge_groups=len(keys), edge_sample_unique=int(chosen_groups.unique().numel()),
                       edge_base_pmax=float(base_edge.max()), edge_proposal_pmax=float(proposal.max()),
                       edge_reference_entropy=_entropy(reference), edge_proposal_entropy=_entropy(proposal),
                       edge_proposal_kl=divergence, edge_effective_tilt=tilt,
                       edge_reward_threshold=tau, edge_reference_probs=reference.cpu().tolist(),
                       edge_proposal_probs=proposal.cpu().tolist())
    return sequences, diagnostics
