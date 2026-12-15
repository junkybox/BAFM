import unittest
from bafm.large_train import make_jobs
from bafm.paths import project_path
import json


class LargeTrainingTests(unittest.TestCase):
    def test_training_and_validation_episode_counts(self):
        split=json.loads(project_path('bafm/audits/map_overlap_01/pilot_split.json').read_text())
        jobs=make_jobs(split,5000,500,23)
        train=[j for j in jobs if j['partition']=='train'];val=[j for j in jobs if j['partition']=='validation']
        self.assertEqual(len(train),5000);self.assertEqual(len(val),500)
        self.assertEqual(len({j['episode_id'] for j in jobs}),5500)
        self.assertEqual(len({j['seed'] for j in jobs}),5500)
        self.assertFalse({j['map_index'] for j in train}&{j['map_index'] for j in val})
        self.assertEqual(jobs,make_jobs(split,5000,500,23))
