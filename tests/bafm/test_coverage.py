import unittest
from bafm.coverage import CoverageProgress, coverage_target, metric_keys
from bafm.config import load


class CoverageTests(unittest.TestCase):
    def test_continue_past_95_and_preserve_first_crossing(self):
        p = CoverageProgress(100, 1.)
        p.observe(94, 0, 0)
        p.observe(95, 5, 10)
        self.assertFalse(p.complete)
        p.observe(99, 8, 20)
        self.assertFalse(p.complete)
        p.observe(100, 12, 30)
        self.assertTrue(p.complete)
        s = p.summary()
        self.assertEqual((s['distance95'], s['time95']), (5, 10))
        self.assertEqual((s['distance100'], s['time100']), (12, 30))
        self.assertEqual(s['remaining_free_cells'], 0)

    def test_one_missing_cell_never_success(self):
        p = CoverageProgress(1000000, 1.)
        p.observe(999999, 10, 20)
        self.assertFalse(p.complete)
        self.assertTrue(p.summary()['success95'])
        self.assertIsNone(p.summary()['distance100'])
        self.assertEqual(p.summary()['remaining_free_cells'], 1)

    def test_initial_completion_and_legacy_default(self):
        p = CoverageProgress(100)
        p.observe(95, 0, 0)
        self.assertTrue(p.complete)
        self.assertEqual(p.summary()['distance95'], 0.)
        self.assertEqual(load()['coverage_target'], .95)
        p = CoverageProgress(100, 1.)
        p.observe(100, 0, 0)
        self.assertEqual(p.summary()['time100'], 0.)

    def test_fractional_threshold_ceil(self):
        p = CoverageProgress(101, .95)
        p.observe(95, 1, 1)
        self.assertFalse(p.complete)
        p.observe(96, 2, 2)
        self.assertTrue(p.complete)

    def test_invalid_target(self):
        for target in (0, -1, 1.01, float('nan'), float('inf')):
            with self.assertRaises(ValueError): coverage_target(target)
        with self.assertRaises(ValueError): CoverageProgress(0)

    def test_report_protocol(self):
        self.assertEqual(metric_keys([{}])[2], 'distance95')
        self.assertEqual(metric_keys([{'coverage_target': 1.}])[2], 'distance100')
        with self.assertRaises(ValueError): metric_keys([{}, {'coverage_target': 1.}])


if __name__ == '__main__': unittest.main()
