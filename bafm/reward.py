"""Executed-segment Bayesian reward regression; unexecuted tails stay proxies."""
import torch


def utility(components, weights):
    signed = components.new_tensor([weights[0], *[-w for w in weights[1:]]])
    return components @ signed


class RewardModel:
    def __init__(self, device='cpu', uncertainty=True, gain_only=False):
        self.gain_only = gain_only
        self.device = device
        self.uncertainty = uncertainty
        self.beta = torch.zeros(9, device=device)
        self.cov = torch.eye(9, device=device)
        self.noise = torch.tensor(1., device=device)
        self.ready = False

    def design(self, x):
        return torch.cat([x, torch.ones((*x.shape[:-1], 1), device=x.device)], -1)

    def fit(self, records, min_feedback=16):
        if len(records) < min_feedback:
            return {'reward_ready': False}
        x = torch.stack([r['x'] for r in records]); y = torch.tensor([r['gain_reward'] if self.gain_only else r['reward'] for r in records], device=self.device)
        z = self.design(x)
        hold = torch.arange(len(records), device=self.device) % 5 == 0
        train = ~hold
        cov = torch.linalg.inv(z[train].T @ z[train] + torch.eye(9, device=self.device))
        beta = cov @ z[train].T @ y[train]
        mse = ((z[hold] @ beta - y[hold])**2).mean()
        baseline = ((y[hold]-y[train].mean())**2).mean().clamp_min(.01)
        # Validation-gated model; never labels unexecuted candidates.
        self.ready = bool(torch.isfinite(mse) and mse <= baseline * 1.25)
        if self.ready:
            self.beta, self.cov = beta, cov
            self.noise = mse.clamp_min(.01)
        return {'reward_ready': self.ready, 'reward_val_mse': float(mse), 'reward_null_mse': float(baseline)}

    def predict(self, x, prior, cost=None):
        if not self.ready:
            return prior, torch.ones_like(prior)
        z = self.design(x)
        mean = z @ self.beta
        if self.gain_only:
            if cost is None: raise ValueError("Gain-only reward prediction requires known segment cost")
            mean = mean.clamp_min(0.) - cost
        std = (self.noise * (1 + (z @ self.cov * z).sum(-1))).sqrt()
        return mean, std if self.uncertainty else torch.ones_like(std) * .1


def score_sequences(belief, sequences, reward, config, *, segment_scores=None):
    device = sequences.device
    x = torch.as_tensor(belief.features, device=device)
    if config.get('edge_proposal', False):
        from bafm.edge_proposal import edge_features
        x = torch.as_tensor(edge_features(belief), device=device)
    comp = torch.as_tensor(belief.segment_components, device=device)
    first = sequences[:, 0]
    if segment_scores is None:
        prior = utility(comp, config['weights'])
        cost = comp[:, 0] * config["weights"][0] - prior
        mean, std = reward.predict(x, prior, cost)
        immediate, uncertainty = mean[first], std[first]
    else:
        # Frozen scores are aligned to sampled sequences, including duplicate actions.
        if segment_scores.shape != first.shape or segment_scores.device != device:
            raise ValueError('Expected one segment score per sampled sequence on the same device')
        immediate, uncertainty = segment_scores, torch.zeros_like(segment_scores)
    completion = config.get('frontier_completion', False)
    edge_frontiers = [set() for _ in belief.frontiers]
    first_gain = [0. for _ in belief.frontiers]
    if completion:
        if config.get('route_cost', 0.) != 1.:
            raise ValueError('frontier_completion requires route_cost=1')
        # The measured/predicted immediate edge utility already includes its
        # gain. Credit only additional frontier visibility at the remote target.
        # These sets remain belief proxies, never labels for RewardModel.fit.
        by_coord = {}
        for coord, frontier in zip(belief.coords, belief.frontiers):
            by_coord.setdefault(tuple(coord), set()).update(frontier)
        for i, path in enumerate(belief.paths):
            if not path:
                raise ValueError('frontier_completion requires nonempty paths')
            # An edge viewpoint excluded by frontier capping has no recorded
            # visibility set. Empty is an explicitly optimistic approximation.
            edge_frontiers[i] = by_coord.get(tuple(path[0]), set())
            first_gain[i] = len(belief.frontiers[i]-edge_frontiers[i])*config['frontier_area']
    # Remaining route is a discounted static-belief proxy, never a feedback label.
    tails = []
    for seq in sequences.detach().cpu().tolist():
        seen = set(belief.frontiers[seq[0]]) | edge_frontiers[seq[0]]
        tail = 0.
        for k in range(1, len(seq)):
            index, last = seq[k], seq[k-1]
            gain = len(belief.frontiers[index] - seen) * config['frontier_area']
            seen.update(belief.frontiers[index])
            dist = belief.distances[last+1, index+1]
            tail += config['discount']**k * (config['weights'][0]*gain -
                    config['weights'][1]*dist - config['weights'][2]*dist/config['speed'])
        tails.append(tail)
    # The existing tail already charges travel BETWEEN frontier targets.
    # Complete the route cost to the FIRST target, excluding the executed edge
    # whose cost is already present in the segment utility.
    remaining = torch.as_tensor(belief.distances[0, 1:], device=device, dtype=immediate.dtype) - comp[:, 1]
    route_cost = config.get('route_cost', 0.) * remaining.clamp_min(0.) * (
        config['weights'][1] + config['weights'][2] / config['speed'])
    completion_gain = immediate.new_tensor(first_gain)*config['weights'][0]
    return immediate + completion_gain[first] + immediate.new_tensor(tails) - route_cost[first], uncertainty


def event_weights(mean, std, quantile=.75, clip=10., min_ess=.25, uncertainty=True):
    tau = torch.quantile(mean, quantile)
    prob = .5 * torch.erfc((tau-mean)/(std.clamp_min(.1)*2**.5)) if uncertainty else torch.sigmoid((mean-tau)/.1)
    weights = (prob / prob.mean().clamp_min(1e-8)).clamp(max=clip)
    weights = weights / weights.sum().clamp_min(1e-8)
    ess = 1 / weights.square().sum().clamp_min(1e-8)
    return weights.detach(), float(ess), bool(ess >= min_ess * len(mean))
