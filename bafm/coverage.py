"""Evaluator-only cell-count milestones; never passed to the exploration policy."""
from decimal import Decimal, ROUND_CEILING


def coverage_target(value):
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError('coverage target must be in (0, 1]')
    return value


class CoverageProgress:
    def __init__(self, total, target=.95):
        if total <= 0:
            raise ValueError('Map has no free cells')
        self.total = int(total)
        self.target = coverage_target(target)
        self.milestones = {t: None for t in (.95, 1., self.target)}

    def observe(self, observed, distance, elapsed):
        if not 0 <= observed <= self.total:
            raise ValueError('Invalid observed free-cell count')
        self.observed = int(observed)
        for target in self.milestones:
            required = int((Decimal(str(target))*self.total).to_integral_value(rounding=ROUND_CEILING))
            if self.observed >= required and self.milestones[target] is None:
                self.milestones[target] = (float(distance), float(elapsed))

    @property
    def complete(self):
        return self.milestones[self.target] is not None

    def summary(self):
        result = dict(coverage_target=self.target, total_free_cells=self.total,
                      observed_free_cells=self.observed, remaining_free_cells=self.total-self.observed)
        for suffix, target in [('95', .95), ('100', 1.), ('_target', self.target)]:
            hit = self.milestones[target]
            result.update({f'success{suffix}': hit is not None,
                           f'distance{suffix}': hit[0] if hit is not None else None,
                           f'time{suffix}': hit[1] if hit is not None else None})
        return result


def metric_keys(rows):
    """Legacy files default to 95%; reject incompatible evaluation protocols."""
    targets = {r.get('coverage_target', .95) for r in rows}
    if len(targets) != 1:
        raise ValueError('Cannot compare different coverage targets')
    target = targets.pop()
    if target == .95:
        return target, 'success95', 'distance95', 'time95'
    if target == 1.:
        return target, 'success100', 'distance100', 'time100'
    return target, 'success_target', 'distance_target', 'time_target'
