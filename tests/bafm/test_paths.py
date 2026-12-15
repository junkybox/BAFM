import os
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace
from bafm.paths import PROJECT_ROOT, normalize_args, project_path, validate_output
from bafm.config import load
from bafm.train import partition_by_layout


class ProjectPathTests(unittest.TestCase):
    def test_paths_outside_checkout(self):
        before = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertEqual(load('bafm/configs/static.json')['mode'], 'static')
                self.assertEqual(project_path('maps_test'), PROJECT_ROOT/'maps_test')
                args = normalize_args(Namespace(output='runs/bafm/validation/path_test', checkpoint='runs/bafm/training/clean_2gpu_01/best.pt'))
                self.assertTrue(Path(args.output).is_relative_to(PROJECT_ROOT))
                with self.assertRaises(ValueError): validate_output('runs/bafm_bad')
                self.assertEqual(project_path(directory), Path(directory))
            finally:
                os.chdir(before)

    def test_manifest_partition_with_absolute_map_paths(self):
        manifest = project_path('bafm/audits/map_overlap_01/pilot_split.json')
        import json
        indices = json.loads(manifest.read_text())['collection_indices']
        rows = [dict(map_index=i) for i in indices]
        train, val, _, _ = partition_by_layout(rows, split_path=manifest)
        self.assertEqual((len(train), len(val)), (16, 4))
