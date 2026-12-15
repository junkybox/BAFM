"""Prefix-reveal discrete flow. Terminal sampling integrates out jump times."""
import torch
from torch import nn


class PrefixFlow(nn.Module):
    def __init__(self, features=8, hidden=64, belief=True):
        super().__init__()
        self.belief = belief
        self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.start = nn.Parameter(torch.zeros(hidden))
        self.cell = nn.GRUCell(hidden, hidden)
        self.query = nn.Linear(hidden * 2, hidden)
        self.key = nn.Linear(hidden, hidden)

    def encode(self, features):
        return self.encoder(features if self.belief else torch.zeros_like(features))

    def logits(self, encoded, state, used):
        query = self.query(torch.cat([state, encoded.mean(1)], -1))
        scores = (self.key(encoded) * query[:, None]).sum(-1) / encoded.shape[-1] ** .5
        return scores.masked_fill(used, -torch.inf)

    def forward(self, features, sequence):
        """Exact log probability [B]; all candidates must be mutually reachable."""
        if sequence.ndim != 2 or sequence.shape[1] > features.shape[1]:
            raise ValueError('Invalid sequence shape')
        encoded = self.encode(features)
        state = self.start.expand(features.shape[0], -1)
        used = torch.zeros(features.shape[:2], dtype=torch.bool, device=features.device)
        logp = features.new_zeros(features.shape[0])
        rows = torch.arange(features.shape[0], device=features.device)
        for token in sequence.unbind(1):
            if ((token < 0) | (token >= features.shape[1])).any() or used[rows, token].any():
                raise ValueError('Invalid or repeated frontier')
            logp = logp + self.logits(encoded, state, used).log_softmax(-1)[rows, token]
            state = self.cell(encoded[rows, token], state)
            used = used.clone()
            used[rows, token] = True
        return logp

    @torch.no_grad()
    def sample(self, features, count, horizon, generator=None, first=None, probes=None,
               root_support=None):
        if features.ndim != 2 or count < 1 or horizon < 1:
            raise ValueError('Expected [N,F] features, positive count and horizon')
        n = features.shape[0]
        if root_support is not None:
            if (first is not None or probes is not None or root_support.ndim != 2
                    or not 0 < len(root_support) < count or root_support.shape[1] != n
                    or root_support.device != features.device or root_support.dtype != torch.bool
                    or not root_support.any(1).all()):
                raise ValueError('Invalid conditional support or missing reference slot')
        if probes is not None:
            if (first is not None or probes.ndim != 1 or len(probes) >= count
                    or probes.dtype != torch.long or probes.device != features.device
                    or ((probes < 0) | (probes >= n)).any()):
                raise ValueError('Invalid root probes or missing reserved reference slot')
        if first is not None:
            if first.shape != (count,) or first.dtype != torch.long or first.device != features.device:
                raise ValueError('Forced first tokens must be long [count] on the feature device')
            if ((first < 0) | (first >= n)).any():
                raise ValueError('Invalid forced first frontier')
        if n == 0:
            return torch.empty(count, 0, dtype=torch.long, device=features.device)
        encoded = self.encode(features[None].expand(count, -1, -1))
        state = self.start.expand(count, -1)
        used = torch.zeros(count, n, dtype=torch.bool, device=features.device)
        rows = torch.arange(count, device=features.device)
        sequence = []
        for step in range(min(horizon, n)):
            if step == 0 and first is not None:
                token = first
            else:
                logits = self.logits(encoded, state, used)
                if step == 0 and root_support is not None:
                    logits[1:1+len(root_support)].masked_fill_(~root_support, -torch.inf)
                token = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(1)
            if step == 0 and probes is not None:
                # Preserve the complete batch RNG schedule and row zero of Static.
                # Generate each suffix conditionally on its actual first token.
                token[1:1+len(probes)] = probes
            sequence.append(token)
            state = self.cell(encoded[rows, token], state)
            used[rows, token] = True
        return torch.stack(sequence, 1)

    @staticmethod
    def jump_rate(k, horizon, time):
        if not 0 <= k <= horizon or not 0 <= time < 1:
            raise ValueError('Invalid CTMC state/time')
        return (horizon - k) / (1 - time)
