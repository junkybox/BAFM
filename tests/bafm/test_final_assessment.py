import copy
import json
import tempfile
import unittest
from pathlib import Path

from bafm.final_assessment import assess, paired_report, read_rows, validate_pairs, validate_trace


def summary(map_index=0, seed=7):
    return dict(map_index=map_index, seed=seed, map_file=f'{map_index}.png', training_maps=False,
                initial_coverage=.1, steps=1, total_free_cells=100, success95=True,
                coverage_target=.95, distance95=4., time95=5., stop_reason='coverage95',
                collision_count=0, planning_failures=0, coverage=.96, distance=4., modeled_time=5.)


def trace():
    return [dict(step=0, coverage=.96, remaining_free_cells=4, distance=4., time=5.,
                 location_before=[0.,0.], executed_target=[4.,0.], redundant_distance=0.,
                 gain=10., inference_seconds=.01, planning_seconds=.2, fallback=False)]


class FinalAssessmentTests(unittest.TestCase):
    def test_duplicates_missing_pairs_and_changed_map_rejected(self):
        rows=[summary(m,s) for m in (0,1) for s in (7,11)]
        with self.assertRaises(ValueError): validate_pairs({'x':rows+[rows[0]]})
        with self.assertRaises(ValueError): validate_pairs({'x':rows[:3]})
        other=copy.deepcopy(rows);other[0]['map_file']='different.png'
        with self.assertRaises(ValueError): validate_pairs({'x':rows,'y':other})

    def test_equal_truncation_rejected_by_explicit_design(self):
        data={'x':[summary()], 'y':[summary()]}
        with self.assertRaises(ValueError): validate_pairs(data,{(0,7),(0,11)})
        self.assertEqual(validate_pairs(data,{(0,7)}),[(0,7)])

    def test_truncated_write_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'episodes.jsonl';p.write_text(json.dumps(summary()))
            with self.assertRaises(ValueError):read_rows(p,{})
            p.write_text(json.dumps(summary())+'\n')
            self.assertEqual(len(read_rows(p,{})),1)

    def test_incomplete_trace_and_bad_terminal_summary_rejected(self):
        with self.assertRaises(ValueError):validate_trace(summary(),[])
        r=summary();r['distance']=5
        with self.assertRaises(ValueError):validate_trace(r,trace())
        self.assertEqual(validate_trace(summary(),trace())['distance95'],4)

    def test_equal_distance_does_not_imply_equal_paths(self):
        r=summary(); rows=[r]; a={(0,7):[[4.,0.]]};b={(0,7):[[0.,4.]]}
        result=paired_report(rows,rows,a,b)
        self.assertEqual(result['equal_executed_paths'],0)
        self.assertEqual(result['distance_difference_m']['ci95'],[0.,0.])

    def test_completed_sweep_and_explicit_missing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'experiment.json').write_text(json.dumps(dict(started_at='2026-12-01T17:00:00+09:00',coverage_target=.95)))
            with self.assertRaises(FileNotFoundError):assess(p)
            (p/'report.json').write_text(json.dumps(dict(runs={'static':{},'bafm_guarded':{}})))
            for name in ('static','bafm_guarded'):
                f=p/name;f.mkdir()
                (f/'config.json').write_text(json.dumps(dict(mode='static' if name=='static' else 'bafm',coverage_target=.95,max_steps=2,radius=.2,speed=1.,max_frontiers=48,candidates=16,horizon=4)))
                (f/'metadata.json').write_text(json.dumps(dict(seeds=[7],checkpoint_sha256='abc')))
                (f/'episodes.jsonl').write_text(json.dumps(summary())+'\n')
                (f/'trace_0_7.json').write_text(json.dumps(trace()))
            result, rows=assess(p,['static','bafm_guarded'],[0],[7])
            self.assertEqual(result['decision'],'NO_GO_FOR_SUPERIORITY_CLAIM')
            self.assertEqual(len(rows),2)
            self.assertEqual(result['comparisons']['bafm_guarded']['static']['equal_executed_paths'],1)
            self.assertFalse(result['initial_performance_target']['descriptive_distance_improved'])
            # A small gain counts. A tie or a regression does not.
            for distance, improved in ((3.99, True), (4.01, False)):
                trial = summary()
                trial.update(distance=distance, distance95=distance)
                moves = trace()
                moves[0].update(distance=distance, executed_target=[distance, 0.])
                (p/'bafm_guarded'/'episodes.jsonl').write_text(json.dumps(trial)+'\n')
                (p/'bafm_guarded'/'trace_0_7.json').write_text(json.dumps(moves))
                check = assess(p)[0]['initial_performance_target']
                self.assertEqual(check['descriptive_distance_improved'], improved)
            with self.assertRaises(ValueError):assess(p,['static','bafm_guarded','rerank_guarded'],[0],[7])
            with self.assertRaises(ValueError):assess(p,['static','bafm_guarded'],[0],[7,11])
            (p/'bafm_guarded'/'metadata.json').write_text(json.dumps(dict(seeds=[7],checkpoint_sha256='different')))
            with self.assertRaises(ValueError):assess(p,['static','bafm_guarded'],[0],[7])


if __name__=='__main__':unittest.main()
