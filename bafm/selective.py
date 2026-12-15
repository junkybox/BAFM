"""Feedback-triggered first-edge proposals with a graph continuation cost."""
from functools import lru_cache

import numpy as np
import torch

from bafm.counterfactual_policy import FrozenGain
from parameter import NODE_RESOLUTION, UTILITY_RANGE


def open_tour(distances):
    """Exact remaining open tour from each possible first stop in a small set."""
    n = len(distances)

    @lru_cache(None)
    def cost(i, remaining):
        if remaining == 0:
            return 0.
        return min(distances[i, j] + cost(j, remaining ^ (1 << j))
                   for j in range(n) if remaining & (1 << j))

    return np.asarray([cost(i, ((1 << n)-1) ^ (1 << i)) for i in range(n)])


def tour_costs(belief, first):
    """Travel via the first endpoint and then through separated frontier viewpoints."""
    dist = belief.distances[1:, 1:]
    anchors, covered = [], set()
    # Greedy coverage of distinct visible frontiers. Keep DP bounded at eight stops.
    for i in sorted(range(len(dist)), key=lambda i: -len(belief.frontiers[i])):
        if (belief.frontiers[i] - covered and
                all(dist[i, other] > UTILITY_RANGE for other in anchors)):
            anchors.append(i)
            covered.update(belief.frontiers[i])
            if len(anchors) == 8:
                break
    length = belief.segment_components[first, 1].astype(float)
    if not anchors:
        return length, anchors
    tail = open_tour(dist[np.ix_(anchors, anchors)])
    remaining = belief.edge_distances[np.ix_(first, anchors)] + tail
    return length + remaining.min(1), anchors


class SelectivePlanner:
    """No access to coverage, ground truth or unexecuted outcomes."""
    def __init__(self, cfg, info, sensor_range):
        self.cfg = cfg
        predictor_mode = 'cf_upper' if cfg['mode'] in ('defer_upper', 'defer_geo') else 'cf_interval'
        self.bounded = cfg['mode'] in ('defer_bounded', 'defer_geo')
        self.predictor = None if cfg['mode'] == 'transit' else FrozenGain(
            dict(cfg, mode=predictor_mode), info, sensor_range)
        self.deferred = set()
        self.wait_for_progress = False
        self.area = self.distance = 0.
        self.recent_yield = None

    def observe(self, gain, length):
        if length <= 0 or gain < 0 or not np.isfinite([length, gain]).all():
            raise ValueError('Invalid executed feedback')
        self.area += gain
        self.distance += length
        self.recent_yield = gain / length
        if gain > 0:
            self.wait_for_progress = False

    @torch.no_grad()
    def choose(self, policy, features, belief, location, info, generator):
        cfg = self.cfg
        if cfg['mode'].startswith('defer'):
            return self._defer(policy, features, belief, location, info, generator)
        # Convert predicted area differences to metres at measured episode productivity.
        rate = self.area / self.distance if self.distance else 0.
        active = self.recent_yield is not None and self.recent_yield <= rate
        probes = None
        if active:
            representatives = {}
            for i, path in enumerate(belief.paths):
                # Existing belief order favours visible frontiers per travel cost.
                representatives.setdefault(tuple(path[0]), i)
            if len(representatives) > 1:
                slots = list(representatives.values())[:cfg['candidates']-1]
                probes = torch.tensor(slots, device=features.device, dtype=torch.long)
        sequences = policy.sample(features, cfg['candidates'], cfg['horizon'],
                                  generator=generator, probes=probes)
        first = sequences[:, 0].cpu().numpy()
        edges = np.stack([belief.paths[i][0] for i in first])
        distinct = len(np.unique(edges, axis=0))
        log = dict(candidate_unique_first_edges=distinct,
                   candidate_unique_first_targets=len(np.unique(first)),
                   selective_active=probes is not None, selective_rate=rate,
                   selective_last_yield=self.recent_yield,
                   selective_reference=edges[0].tolist(), selective_override=False)
        if probes is None or distinct < 2:
            return sequences[0], None, log
        cost = belief.segment_components[first, 1].astype(float)
        anchors = []
        if cfg['mode'] != 'local_gain':
            cost, anchors = tour_costs(belief, first)
        savings = cost[0] - cost
        advantage = savings.copy()
        segment_prediction = None
        if self.predictor is not None:
            scores, gains, upper, _ = self.predictor.score(belief, sequences, location, info)
            gains = gains.cpu().numpy()
            # Limit influence of a single uncertain scan to one grid spacing.
            advantage += np.clip((gains - gains[0]) / max(rate, 1.), -NODE_RESOLUTION, NODE_RESOLUTION)
        if not np.isfinite(advantage).all():
            raise ValueError('Non-finite selective planning score')
        # Keep the reference available even when it backtracks out of a cul-de-sac.
        eligible = (belief.segment_components[first, 4] == 0) & np.any(edges != edges[0], axis=1)
        best = int(np.argmax(np.where(eligible, advantage, -np.inf)))
        chosen = best if eligible[best] and advantage[best] > NODE_RESOLUTION * .5 else 0
        log.update(selective_override=chosen != 0, selective_anchor_count=len(anchors),
                   selective_travel_saving_m=float(savings[chosen]),
                   selective_advantage_m=float(advantage[chosen]))
        if self.predictor is not None:
            segment_prediction = float(scores[chosen])
            log.update(selective_predicted_gain=float(gains[chosen]),
                       selective_reference_gain=float(gains[0]), selective_upper=float(upper[chosen]))
        return sequences[chosen], segment_prediction, log

    def _defer(self, policy, features, belief, location, info, generator):
        """Condition root reveals on outstanding frontier *locations*, never stale indices."""
        dist = belief.distances[0, 1:]
        frontiers = belief.frontiers
        available = np.array([bool(f - self.deferred) for f in frontiers])
        restored = not available.any()
        if restored:
            self.deferred.clear()
            available[:] = True
            # Do not immediately defer the same frontier on the way back.
            self.wait_for_progress = self.bounded
        local = set().union(*(frontiers[i] for i in np.flatnonzero(dist <= UTILITY_RANGE)))
        local.difference_update(self.deferred)
        outside = np.array([bool(f - self.deferred - local) for f in frontiers])
        probe = (not self.wait_for_progress and 0 < len(local) <= 8
                 and outside.any() and self.area > 0)
        masks = [] if available.all() else [available]
        if probe:
            masks.append(outside)
        support = torch.as_tensor(np.stack(masks), device=features.device) if masks else None
        sequences = policy.sample(features, self.cfg['candidates'], self.cfg['horizon'],
                                  generator=generator, root_support=support)
        first = sequences[:, 0].cpu().numpy()
        edges = np.stack([belief.paths[i][0] for i in first])
        current = 0 if available[first[0]] else 1
        ref = first[current]
        log = dict(candidate_unique_first_edges=len(np.unique(edges, axis=0)),
                   candidate_unique_first_targets=len(np.unique(first)),
                   selective_reference=edges[0].tolist(), selective_active=bool(masks),
                   selective_restored=bool(restored), selective_local_frontiers=len(local),
                   selective_new_deferral=False)
        # The one-scan predictor is valid only for the next executed endpoint.
        # A remote target's first zero-gain transit step says little about its value.
        if (probe and len(belief.paths[ref]) == 1 and dist[ref] <= UTILITY_RANGE
                and not outside[ref] and not np.array_equal(edges[current], edges[len(masks)])):
            alternative = first[len(masks)]
            detour = dist[ref] + belief.distances[ref+1, alternative+1] - dist[alternative]
            if detour > 1.e-6:
                _, gains, upper, _ = self.predictor.score(
                    belief, sequences[current:current+1], location, info)
                # Charge only a quarter of the detour at the realised area per metre.
                threshold = .25 * self.area / self.distance * detour
                log.update(selective_reference_gain=float(gains[0]), selective_upper=float(upper[0]),
                           selective_travel_saving_m=float(detour), selective_threshold=threshold)
                # Limit the opportunity cost of skipping this one scan, not
                # the potential return of the entire unobserved branch.
                if float(gains[0]) < threshold and (not self.bounded or float(upper[0]) <= NODE_RESOLUTION**2):
                    self.deferred.update(local)
                    current = len(masks)
                    log['selective_new_deferral'] = True
        log.update(selective_override=not np.array_equal(edges[current], edges[0]),
                   selective_pending=len(self.deferred))
        return sequences[current], None, log
