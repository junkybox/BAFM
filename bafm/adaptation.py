"""Fixed-base conditional projection, bounded updates, and full-state rollback."""
from copy import deepcopy
import time
import torch
from bafm.reward import event_weights, score_sequences


class Adapter:
    def __init__(self, policy, reward, config):
        self.policy, self.reward, self.config = policy, reward, config
        self.base = deepcopy(policy).eval().requires_grad_(False)
        device = next(policy.parameters()).device
        self.generator = torch.Generator(device=device).manual_seed(torch.initial_seed()+104729)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=config['adapt_lr'])
        self.records = []
        self.saved = None
        self.reference = None
        self.since_update = []

    def observe(self, x, reward, known_cost=0.):
        self.records.append({'x': x.detach().clone(), 'reward': float(reward), 'gain_reward': float(reward + known_cost)})
        self.records = self.records[-self.config['replay_size']:]
        if self.saved is not None:
            self.since_update.append(float(reward))

    def restore(self, snapshot):
        self.policy.load_state_dict(snapshot[0]); self.optimizer.load_state_dict(snapshot[1])

    def update(self, belief, step):
        cfg = self.config
        if step % cfg['adapt_frequency'] or not self.records:
            return {}
        start = time.perf_counter()
        result = self.reward.fit(self.records, cfg['min_feedback'])
        if cfg.get('edge_proposal', False):
            # Opt-in analytic first-reveal projection: the reward posterior is
            # fitted here; the conditional edge distribution is computed at the
            # current belief in sample_edges. No redundant neural projection.
            result['adapt_seconds'] = time.perf_counter()-start
            return result
        if self.saved is not None and len(self.since_update) >= cfg['rollback_window']:
            average = sum(self.since_update)/len(self.since_update)
            if average < self.reference - cfg['rollback_drop']:
                self.restore(self.saved); result['realized_rollback'] = True
            self.saved = None
        if self.saved is not None or cfg['mode'] not in ('bafm', 'online') or not self.reward.ready or not len(belief.features):
            result['adapt_seconds'] = time.perf_counter()-start
            return result
        device = next(self.policy.parameters()).device
        features = torch.as_tensor(belief.features, device=device)
        # Sample fresh from the original base at THIS belief: p_base/q = 1.
        sequences = self.base.sample(features, cfg['adapt_samples'], cfg['horizon'], generator=self.generator)
        with torch.no_grad():
            mean, std = score_sequences(belief, sequences, self.reward, cfg)
            if cfg['mode'] == 'bafm':
                w, ess, valid = event_weights(mean, std, cfg['quantile'], cfg['weight_clip'],
                                              cfg['min_ess'], cfg['uncertainty'])
            else:
                # Conventional advantage-weighted projection; explicitly not CbAS.
                w = ((mean-mean.mean())/mean.std(unbiased=False).clamp_min(1.)).softmax(0)
                ess, valid = float(1/w.square().sum()), True
        result['ess'] = ess
        if not valid:
            result['adapt_seconds'] = time.perf_counter()-start
            return result
        batch = features[None].expand(len(sequences), -1, -1)
        snapshot = (deepcopy(self.policy.state_dict()), deepcopy(self.optimizer.state_dict()))
        with torch.no_grad():
            before = self.policy(batch, sequences)
        for _ in range(cfg['adapt_steps']):
            logp = self.policy(batch, sequences)
            # Base cross entropy equals KL(base||policy) up to a fixed constant.
            loss = -(w*logp).sum() - cfg['regularization']*logp.mean()
            self.optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.)
            self.optimizer.step()
        with torch.no_grad():
            after = self.policy(batch, sequences)
            change = float((after-before).abs().mean())
            accepted = bool(torch.isfinite(after).all() and change <= cfg['max_log_change'] and
                            (w*(after-before)).sum() >= -1e-6)
        if not accepted:
            self.restore(snapshot)
        else:
            self.saved = snapshot
            self.reference = sum(r['reward'] for r in self.records[-cfg['rollback_window']:]) / min(len(self.records), cfg['rollback_window'])
            self.since_update = []
        result.update(adapt_accepted=accepted, log_probability_change=change,
                      adapt_seconds=time.perf_counter()-start)
        return result
