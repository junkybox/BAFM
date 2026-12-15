"""Original node diffusion weights under the common B-AFM evaluation harness."""
from collections import deque
import numpy as np
import torch
from parameter import NODE_RESOLUTION


class DarePolicy:
    def __init__(self, checkpoint, device):
        import dill
        import hydra
        with open(checkpoint, 'rb') as f:
            payload = torch.load(f, map_location=device, pickle_module=dill)
        cfg = payload['cfg']
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg, output_dir='/tmp/bafm_dare_workspace')
        workspace.load_payload(payload, include_keys=[])
        self.policy = (workspace.ema_model if cfg.training.use_ema else workspace.model).to(device).eval()
        self.device = device
        self.history = deque(maxlen=self.policy.n_obs_steps)

    @torch.no_grad()
    def propose(self, agent, count, location):
        values = agent.get_observation()
        names = ['node_inputs', 'node_padding_mask', 'edge_mask', 'current_index', 'current_edge', 'edge_padding_mask']
        obs = {name: value.squeeze(0).to(self.device) for name, value in zip(names, values)}
        self.history.append(obs)
        while len(self.history) < self.history.maxlen:
            self.history.append(obs)
        batch = {k: torch.stack([o[k] for o in self.history])[None].expand(count, *([-1]*(obs[k].ndim+1))) for k in names}
        out = self.policy.predict_action(batch)['action_pred']
        proposals = out[:, self.policy.n_obs_steps-1].cpu().numpy()
        # Original DARE checkpoint family uses waypoint deltas.
        return location + np.round(proposals/NODE_RESOLUTION)*NODE_RESOLUTION
