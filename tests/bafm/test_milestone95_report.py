import unittest

from bafm.milestone95_report import at95, estimate


def fixture():
    trace = [dict(coverage=c, remaining_free_cells=100-round(c*100),
                  distance=d, time=t, redundant_distance=r, gain=g,
                  inference_seconds=.01, planning_seconds=.2,
                  adapt_seconds=a, fallback=False)
             for c, d, t, r, g, a in [(0.9, 4, 5, 0, 10, 0),
                                      (0.96, 9, 15, 2, 6, .5),
                                      (1., 30, 50, 12, 4, 10)]]
    summary = dict(map_index=0, seed=1, initial_coverage=.8, steps=3,
                   total_free_cells=100, success95=True, distance95=9., time95=15.,
                   stop_reason='coverage100', collision_count=0, planning_failures=0)
    return summary, trace


class MilestoneReportTests(unittest.TestCase):
    def test_excludes_costs_after_first_crossing(self):
        summary, trace = fixture()
        result = at95(summary, trace)
        self.assertEqual(result['steps'], 2)
        self.assertEqual(result['distance95'], 9)
        self.assertEqual(result['time95'], 15)
        self.assertEqual(result['redundant_distance'], 2)
        self.assertEqual(result['adaptation_seconds'], .5)
        self.assertEqual(result['planning_seconds'], .4)
        self.assertEqual(result['efficiency'], 16/9)
        self.assertEqual(result['collision_count'], 0)

    def test_initial_crossing_needs_no_steps(self):
        summary, trace = fixture()
        summary.update(initial_coverage=.96, distance95=0., time95=0.)
        result = at95(summary, trace)
        self.assertEqual(result['steps'], 0)
        self.assertEqual(result['distance95'], 0)
        self.assertEqual(result['adaptation_seconds'], 0)

    def test_failure_is_retained(self):
        summary, trace = fixture()
        summary.update(steps=1, success95=False, distance95=None, time95=None,
                       stop_reason='no_safe_route', planning_failures=1)
        result = at95(summary, trace[:1])
        self.assertFalse(result['success95'])
        self.assertIsNone(result['distance95'])
        self.assertEqual(result['planning_failures'], 1)

    def test_positive_full_run_safety_counts_are_not_assigned_to_prefix(self):
        summary, trace = fixture()
        summary.update(collision_count=1, planning_failures=1)
        result = at95(summary, trace)
        self.assertIsNone(result['collision_count'])
        self.assertIsNone(result['planning_failures'])

    def test_rejects_incomplete_or_inconsistent_trace(self):
        summary, trace = fixture()
        with self.assertRaises(ValueError):
            at95(summary, trace[:1])
        summary['distance95'] = 30
        with self.assertRaises(ValueError):
            at95(summary, trace)

    def test_bootstrap_keeps_seeds_in_map_clusters(self):
        rows = [dict(map_index=m, value=v) for m, v in [(0, 1), (0, 1), (1, 3), (1, 3)]]
        original = estimate(rows, 'value')
        duplicated = estimate(rows*2, 'value')
        self.assertEqual(original['maps'], 2)
        self.assertEqual(original['mean'], 2)
        self.assertEqual(original['ci95'], [1., 3.])
        self.assertEqual(original['ci95'], duplicated['ci95'])


if __name__ == '__main__':
    unittest.main()
