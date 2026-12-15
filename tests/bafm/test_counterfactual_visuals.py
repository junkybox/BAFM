import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from bafm.visualize import save_counterfactual_visuals


class CounterfactualVisualTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='bafm_counterfactual_visual_')
        self.root = Path(self.temporary.name)
        self.example = self.root/'example'
        self.example.mkdir()
        self.metadata = {'plans':[{'world':[[0.,0.],[1.,1.]],'cells':[[1,1],[2,2]],'first_edge':0}],
                         'gain_weight':.01,'margin':0.,'snapshot_step':3}
        historical = np.full((8,8),127,dtype=np.int64)
        historical[1:4,1:4] = 255
        observed = historical.copy(); observed[4,2] = 255
        self.arrays = {'historical_map':historical,'observed_map_lag_0':historical,
                       'observed_map_lag_1':observed,'bounds_lag_0':np.array([[0.,2.]]),
                       'bounds_lag_1':np.array([[.5,1.5]]),'costs':np.array([.1]),
                       'map_origin_xy':np.array([-1.,-1.]),'cell_size':np.array(1.),
                       'start_world_xy':np.array([0.,0.])}

    def tearDown(self):
        self.temporary.cleanup()

    def save_inputs(self):
        (self.example/'example.json').write_text(json.dumps(self.metadata),encoding='utf-8')
        np.savez_compressed(self.example/'example.npz',**self.arrays)

    def render(self):
        return save_counterfactual_visuals(self.example,self.root/'gifs','short',0,7)

    def test_short_episode_existing_lags_and_no_overwrite(self):
        self.save_inputs()
        result = self.render()
        self.assertEqual(result['lags'],[0,1])
        with Image.open(result['gif']) as gif: self.assertEqual(gif.n_frames,2)
        self.assertTrue(Path(result['final_png']).is_file())
        original = Path(result['gif']).read_bytes()
        with self.assertRaises(FileExistsError): self.render()
        self.assertEqual(Path(result['gif']).read_bytes(),original)

    def test_custom_lags_sorted_and_invalid_pairs_rejected(self):
        self.arrays['observed_map_lag_3'] = self.arrays.pop('observed_map_lag_1')
        self.arrays['bounds_lag_3'] = self.arrays.pop('bounds_lag_1')
        self.save_inputs()
        result = self.render()
        self.assertEqual(result['lags'],[0,3])
        with Image.open(result['gif']) as gif: self.assertEqual(gif.n_frames,2)

    def test_missing_bounds_or_lag_zero_rejected(self):
        self.arrays.pop('bounds_lag_1')
        self.save_inputs()
        with self.assertRaisesRegex(ValueError,'lag keys differ'): self.render()
        self.arrays.pop('observed_map_lag_0')
        self.save_inputs()
        with self.assertRaisesRegex(ValueError,'include lag 0'): self.render()

    def test_invalid_snapshot_step_rejected(self):
        for value in (None,True,-1,1.5,'3'):
            with self.subTest(value=value):
                self.metadata['snapshot_step'] = value
                self.save_inputs()
                with self.assertRaisesRegex(ValueError,'snapshot_step'): self.render()


if __name__ == '__main__': unittest.main()
