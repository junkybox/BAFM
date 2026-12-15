"""Frozen one-scan gain reranking on the sampled PrefixFlow bank."""
import hashlib
import json

import numpy as np
import torch

from bafm.config import CF_MODES
from bafm.counterfactual import RayCache, plan_bounds
from bafm.counterfactual_predictor import FEATURE_VERSION, GainPredictor, extract_inputs
from bafm.paths import project_path
from bafm.reward import utility
from classes.utils import get_cell_position_from_coords


class FrozenGain:
    """Score each distinct first action once, before seeing its outcome."""
    def __init__(self, cfg, info, sensor_range):
        if cfg['mode'] not in CF_MODES:
            raise ValueError('Unknown frozen gain policy')
        self.device = torch.device(cfg['device'])
        self.weights = cfg['weights']
        self.sensor_range = sensor_range
        self.cell_size = info.cell_size
        self.cache = RayCache(info.map.shape, round(sensor_range / info.cell_size))
        self.models = []
        self.hashes = {}
        self.protocol = None
        mode = cfg['mode'].removeprefix('cf_')
        if mode == 'upper':
            return
        for seed in (0, 1, 2):
            folder = project_path(cfg['predictor_dir']) / f'seed_{seed}' / mode
            path = folder / 'best.pt'
            manifest = json.loads((folder / 'training_metrics.json').read_text())
            with path.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if digest != manifest['checkpoint_sha256']:
                raise ValueError(f'Incorrect predictor digest: {path}')
            state = torch.load(path, map_location='cpu', weights_only=True)
            if (state['mode'] != mode or state['model_seed'] != seed
                    or state['feature_version'] != FEATURE_VERSION
                    or state['protocol_sha256'] != manifest['protocol_sha256']
                    or self.protocol not in (None, state['protocol_sha256'])):
                raise ValueError(f'Incompatible predictor: {path}')
            self.protocol = state['protocol_sha256']
            self.hashes[str(seed)] = digest
            model = GainPredictor(state['hidden'])
            model.load_state_dict(state['model'])
            self.models.append(model.eval().requires_grad_(False).to(self.device))

    @torch.inference_mode()
    def score(self, belief, sequences, location, info):
        if info.cell_size != self.cell_size or info.map.shape != self.cache.shape:
            raise ValueError('Map geometry changed during the episode')
        first = sequences[:, 0].cpu().numpy()
        edges = np.stack([belief.paths[i][0] for i in first])
        points, indices, inverse = np.unique(edges, axis=0, return_index=True, return_inverse=True)
        cells = get_cell_position_from_coords(points, info, check_negative=False).reshape(-1, 2)
        # Use the pre-action partial map for BOTH arguments, even after a revisit.
        bounds = plan_bounds(info.map, info.map, cells[:, None, :], info.cell_size, self.cache)
        comp = belief.segment_components[first[indices]]
        upper = torch.as_tensor(bounds[:, 1], device=self.device, dtype=torch.float32)
        gain = upper
        if self.models:
            robot = get_cell_position_from_coords(location, info, check_negative=False)
            costs = comp[:, 1:].astype(np.float64) @ self.weights[1:]
            patches, scalars = extract_inputs(info.map, cells, robot, info.cell_size,
                                              self.sensor_range, costs, bounds)
            x = torch.as_tensor(patches, device=self.device)
            z = torch.as_tensor(scalars, device=self.device)
            gain = torch.stack([model(x, z, upper) for model in self.models]).mean(0)
            if not torch.isfinite(gain).all():
                raise ValueError('Non-finite predicted scan gain')
            gain = gain.clamp_min(0).minimum(upper)
        components = torch.as_tensor(comp, device=self.device).clone()
        components[:, 0] = gain
        scores = utility(components, self.weights)
        order = torch.as_tensor(inverse.reshape(-1), device=self.device)
        return scores[order], gain[order], upper[order], len(points)
