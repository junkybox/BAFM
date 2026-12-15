"""Historical belief만 사용하는 작은 gain predictor와 feedback loss.

Occupancy patches는 학습 특징이며 safety/visibility certificate가 아니다. Exact
geometry bounds는 별도 counterfactual module에서 계산한다. Posterior interval은
학습 label로만 사용하며 feature extractor와 predictor에는 전달하지 않는다.
"""
import numbers

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bafm.counterfactual import _map, _poses, _positive_real


FEATURE_VERSION = 'occupancy_area_v1'
PATCH_SIZE = 33
SCALAR_DIM = 8
GAIN_SCALE = 100.0  # m²; loss normalization, not a physical upper bound.
SCALAR_FIELDS = ('relative_x_over_range','relative_y_over_range','distance_over_range',
                 'known_cost_over_100','prior_lower_m2_over_100','prior_upper_m2_over_100',
                 'sensor_range_m_over_20','cell_size_m')


def extract_inputs(observed_map, poses_cells, location_cell, cell_size,
                   sensor_range_m, costs, prior_bounds):
    """Return independent float32 patches [N,3,33,33], scalars [N,8].

    Input observed_map는 decision 시점의 historical partial map이어야 한다.
    FREE/OCCUPIED/UNKNOWN one-hot crop을 adaptive average pooling하여 fraction으로
    만든다. Crop radius=round(sensor_range_m/cell_size), 외부는 OCCUPIED이다.
    Scalar 순서는 SCALAR_FIELDS이며 수치 안정성을 위해 [-20,20]으로 clipping한다.
    실제 world, 실행 후 map, posterior bounds, observed gain은 입력하지 않는다.
    """
    observed = np.asarray(observed_map)
    if observed.ndim != 2 or 0 in observed.shape:
        raise ValueError('observed_map must be a nonempty 2D occupancy map')
    observed = _map(observed,observed.shape)
    poses = _poses(poses_cells,observed.shape)
    location = _poses([location_cell],observed.shape)[0]
    if any(observed[y,x] != 255 for x,y in [location,*poses]):
        raise ValueError('robot and candidate poses must be observed FREE cells')
    cell_size = _positive_real(cell_size,'cell_size')
    sensor_range_m = _positive_real(sensor_range_m,'sensor_range_m')
    costs = np.asarray(costs,dtype=np.float64)
    prior = np.asarray(prior_bounds,dtype=np.float64)
    if (costs.shape != (len(poses),) or prior.shape != (len(poses),2)
            or not np.isfinite(costs).all() or not np.isfinite(prior).all()
            or np.any(costs < 0) or np.any(prior < 0) or np.any(prior[:,0] > prior[:,1])):
        raise ValueError('costs/prior_bounds must be finite, nonnegative and ordered')
    radius_value = sensor_range_m/cell_size
    if not np.isfinite(radius_value): raise ValueError('nonfinite crop radius')
    radius = int(round(radius_value))
    side = 2*radius+1
    crops = np.empty((len(poses),3,side,side),dtype=np.float32)
    height,width = observed.shape
    for i,(x,y) in enumerate(poses):
        crop = np.full((side,side),1,dtype=np.int64)
        x0,x1 = max(0,x-radius),min(width,x+radius+1)
        y0,y1 = max(0,y-radius),min(height,y+radius+1)
        crop[y0-y+radius:y1-y+radius,x0-x+radius:x1-x+radius] = observed[y0:y1,x0:x1]
        for channel,state in enumerate((255,1,127)): crops[i,channel] = crop == state
    patches = F.adaptive_avg_pool2d(torch.from_numpy(crops),(PATCH_SIZE,PATCH_SIZE)).numpy().copy()
    relative = (np.asarray(poses,dtype=np.float64)-np.asarray(location))*cell_size/sensor_range_m
    scalars = np.column_stack((relative,np.linalg.norm(relative,axis=1),costs/GAIN_SCALE,
                               prior[:,0]/GAIN_SCALE,prior[:,1]/GAIN_SCALE,
                               np.full(len(poses),sensor_range_m/20.),np.full(len(poses),cell_size)))
    scalars = np.clip(scalars,-20.,20.).astype(np.float32,copy=True)
    return patches,scalars


class GainPredictor(nn.Module):
    """Small shared CNN; prior_upper * sigmoid(logit) gives gain in m²."""
    def __init__(self, hidden=32):
        super().__init__()
        if isinstance(hidden,bool) or not isinstance(hidden,numbers.Integral) or hidden < 4:
            raise ValueError('hidden must be an integer >= 4')
        self.hidden = int(hidden)
        self.encoder = nn.Sequential(nn.Conv2d(3,hidden//2,5,padding=2),nn.SiLU(),
                                     nn.Conv2d(hidden//2,hidden,3,stride=2,padding=1),nn.SiLU(),
                                     nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.head = nn.Sequential(nn.Linear(hidden*16+SCALAR_DIM,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def forward(self, patches, scalars, prior_upper):
        if not all(isinstance(x,torch.Tensor) for x in (patches,scalars,prior_upper)):
            raise ValueError('predictor inputs must be torch tensors')
        if patches.ndim not in (4,5) or tuple(patches.shape[-3:]) != (3,PATCH_SIZE,PATCH_SIZE):
            raise ValueError('patches must be [N,3,33,33] or [B,N,3,33,33]')
        shape = patches.shape[:-3]
        if scalars.shape != (*shape,SCALAR_DIM) or prior_upper.shape != shape or 0 in shape:
            raise ValueError('scalar/upper dimensions must match the patch batch')
        parameter = self.head[-1].weight
        if any(x.device != parameter.device for x in (patches,scalars,prior_upper)):
            raise ValueError('all inputs and model must be on the same device')
        if (not all(torch.isfinite(x).all() for x in (patches,scalars,prior_upper))
                or torch.any(prior_upper < 0)):
            raise ValueError('inputs must be finite and prior_upper nonnegative')
        patches,scalars,prior_upper = (x.to(dtype=parameter.dtype) for x in (patches,scalars,prior_upper))
        encoded = self.encoder(patches.reshape(-1,3,PATCH_SIZE,PATCH_SIZE))
        logits = self.head(torch.cat((encoded,scalars.reshape(-1,SCALAR_DIM)),dim=-1)).reshape(shape)
        return prior_upper*torch.sigmoid(logits)


def feedback_loss(predictions, batch, mode, alpha=1., pair_weight=.1, return_details=False):
    """Per-snapshot normalized feedback losses; no interval midpoint labels.

    predictions: [B,N]. batch keys: valid, executed_mask [B,N] bool;
    executed_gain [B,N] (or [B] shared only at executed_mask); prior_upper [B,N];
    posterior_bounds [B,N,2]; costs [B,N]; feedback_valid [B] or [B,N] bool;
    gain_weight scalar. Padding/unobserved labels contribute nothing; a nonfinite
    value in an explicitly available label is a data error and raises ValueError.
    Finite contradictory labels outside the prior interval raise ValueError.
    Each component averages within each snapshot, then over B, including zero
    contributions for snapshots lacking that component. Interval loss applies only
    to nonexecuted, tightened labels. Pairwise loss uses certified utility ordering.
    """
    if mode not in ('executed','interval','pairwise'): raise ValueError('unknown feedback mode')
    alpha = _positive_real(alpha,'alpha',allow_zero=True)
    pair_weight = _positive_real(pair_weight,'pair_weight',allow_zero=True)
    if not isinstance(predictions,torch.Tensor) or predictions.ndim != 2 or 0 in predictions.shape:
        raise ValueError('predictions must have nonempty shape [B,N]')
    if not predictions.is_floating_point(): raise ValueError('predictions must be floating point')
    shape = predictions.shape
    device,dtype = predictions.device,predictions.dtype

    def label(name, expected_shape):
        value = torch.as_tensor(batch[name],device=device,dtype=dtype).detach()
        if value.shape != expected_shape: raise ValueError(f'{name} has wrong shape')
        return value

    def mask(name, allow_record=False):
        value = torch.as_tensor(batch[name],device=device)
        if value.dtype != torch.bool: raise ValueError(f'{name} must be boolean')
        if allow_record and value.shape == (shape[0],): value = value[:,None].expand(shape)
        if value.shape != shape: raise ValueError(f'{name} has wrong shape')
        return value

    valid = mask('valid')
    executed = mask('executed_mask') & valid
    feedback_valid = mask('feedback_valid',allow_record=True) & valid
    upper = label('prior_upper',shape)
    if torch.any(valid & (~torch.isfinite(upper) | (upper < 0))):
        raise ValueError('valid prior_upper must be finite and nonnegative')
    if torch.any(valid & ~torch.isfinite(predictions)):
        raise ValueError('valid predictions must be finite')
    prediction = torch.where(valid,predictions,torch.zeros_like(predictions))
    upper = torch.where(valid,upper,torch.zeros_like(upper))
    tolerance = 1e-5+upper*1e-6
    target = torch.as_tensor(batch['executed_gain'],device=device,dtype=dtype).detach()
    if target.shape == (shape[0],): target = target[:,None].expand(shape)
    if target.shape != shape: raise ValueError('executed_gain has wrong shape')
    # Immediate executed feedback remains observed when the later lag is censored.
    # feedback_valid gates only posterior interval/ranking labels.
    if torch.any(executed & ~torch.isfinite(target)):
        raise ValueError('available executed_gain must be finite')
    executed_valid = executed
    if torch.any(executed_valid & ((target < -tolerance) | (target > upper+tolerance))):
        raise ValueError('executed_gain contradicts prior bounds')
    target = torch.where(executed_valid,target.clamp_min(0.).minimum(upper),torch.zeros_like(target))

    def average(values, selection):
        safe = torch.where(selection,values,torch.zeros_like(values))
        dimensions = tuple(range(1,safe.ndim))
        return (safe.sum(dim=dimensions)/selection.sum(dim=dimensions).clamp_min(1)).mean()

    prior_term = average((F.relu(-prediction).square()+F.relu(prediction-upper).square())/GAIN_SCALE**2,valid)
    executed_term = average(((prediction-target)/GAIN_SCALE).square(),executed_valid)
    interval_term = prediction.sum()*0.
    pairwise_term = prediction.sum()*0.
    interval_count = pair_count = 0
    if mode != 'executed':
        posterior = label('posterior_bounds',(*shape,2))
        if torch.any(feedback_valid & ~torch.isfinite(posterior).all(dim=-1)):
            raise ValueError('available posterior_bounds must be finite')
        posterior_valid = feedback_valid
        lower_post,upper_post = posterior.unbind(-1)
        contradiction = (lower_post < -tolerance) | (upper_post > upper+tolerance) | (lower_post > upper_post+tolerance)
        if torch.any(posterior_valid & contradiction): raise ValueError('posterior bounds contradict prior bounds')
        lower_post = torch.where(posterior_valid,lower_post.clamp_min(0.).minimum(upper),torch.zeros_like(upper))
        upper_post = torch.where(posterior_valid,upper_post.clamp_min(0.).minimum(upper),torch.zeros_like(upper))
        # Tolerated floating point interval inversion is collapsed conservatively.
        lower_post = lower_post.minimum(upper_post)
        tightened = (lower_post > tolerance) | (upper_post < upper-tolerance)
        interval_mask = posterior_valid & ~executed & tightened
        interval_term = average((F.relu(lower_post-prediction).square()+F.relu(prediction-upper_post).square())/GAIN_SCALE**2,
                                interval_mask)
        interval_count = int(interval_mask.sum().item())
        if mode == 'pairwise':
            costs = label('costs',shape)
            if torch.any(valid & (~torch.isfinite(costs) | (costs < 0))):
                raise ValueError('valid candidate costs must be finite and nonnegative')
            gain_weight = _positive_real(batch['gain_weight'],'gain_weight',allow_zero=True)
            pair_valid = posterior_valid & torch.isfinite(costs) & (costs >= 0)
            costs = torch.where(pair_valid,costs,torch.zeros_like(costs))
            lo_utility = gain_weight*lower_post-costs
            hi_utility = gain_weight*upper_post-costs
            pair_mask = pair_valid[:,:,None] & pair_valid[:,None,:]
            pair_mask &= lo_utility[:,:,None] > hi_utility[:,None,:]+1e-6
            estimate = gain_weight*prediction-costs
            scaled_difference = (estimate[:,:,None]-estimate[:,None,:])/max(gain_weight*GAIN_SCALE,1e-6)
            pairwise_term = average(F.softplus(-scaled_difference),pair_mask)
            pair_count = int(pair_mask.sum().item())
    loss = executed_term+prior_term+alpha*interval_term+pair_weight*pairwise_term
    if not torch.isfinite(loss): raise ValueError('feedback loss is nonfinite')
    if not return_details: return loss
    return {'loss':loss,'executed':executed_term,'prior':prior_term,'interval':interval_term,
            'pairwise':pairwise_term,'executed_count':int(executed_valid.sum().item()),
            'interval_count':interval_count,'pair_count':pair_count,'snapshots':shape[0]}
