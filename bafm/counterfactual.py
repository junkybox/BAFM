"""고정된 관측 plan의 historical FREE-coverage에 대한 geometry bounds.

정적 binary occupancy와 정확한 cell pose를 가정한다. 실제 world를 입력받지
않으며, UNKNOWN을 각각 OCCUPIED/FREE로 완성한 두 지도에서 FREE visibility를
계산한다. Ray 순서·rounding·endpoint는 classes.env.sensor.sensor_work와 같다.
Adaptive policy return, 관측 noise, pose uncertainty에 대한 bound는 아니다.
연결된 collision-free route와 robot footprint 검사는 호출하는 planner의 책임이다.
"""
from collections import OrderedDict
import numbers

import numpy as np


OCCUPIED, UNKNOWN, FREE = 1, 127, 255
_POPCOUNT = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def _positive_real(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return value


def _map(value, shape):
    array = np.asarray(value)
    if (array.shape != shape or not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)):
        raise ValueError(f'map must be numeric with shape {shape}')
    if not np.isin(array, (OCCUPIED, UNKNOWN, FREE)).all():
        raise ValueError('map contains invalid occupancy states; expected 1, 127, 255')
    return array


def _poses(value, shape):
    array = np.asarray(value)
    if (array.ndim != 2 or array.shape[1] != 2 or len(array) == 0
            or not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)):
        raise ValueError('poses must be a nonempty numeric [L,2] array of integer XY cells')
    if not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
        raise ValueError('pose coordinates must be finite integers')
    if (np.any(array < 0) or np.any(array[:,0] >= shape[1])
            or np.any(array[:,1] >= shape[0])):
        raise ValueError('pose lies outside the map')
    return [tuple(map(int, row)) for row in array]


class RayCache:
    """Pose별 exact sensor ray indices를 bounded LRU에 보관한다.

    shape is (height,width), poses are integer (x,y), radius is in cells.
    UNKNOWN→FREE completion은 unknown_as_free=True로 명시한다.
    """
    def __init__(self, shape, radius_cells, max_entries=128):
        if (not isinstance(shape, (tuple,list)) or len(shape) != 2
                or any(isinstance(s,(bool,np.bool_)) or not isinstance(s,numbers.Integral)
                       or s <= 0 for s in shape)):
            raise ValueError('shape must contain two positive integers')
        if (isinstance(max_entries,(bool,np.bool_))
                or not isinstance(max_entries,numbers.Integral) or max_entries <= 0):
            raise ValueError('max_entries must be a positive integer')
        self.shape = tuple(map(int,shape))
        self.radius_cells = _positive_real(radius_cells,'radius_cells')
        self.max_entries = int(max_entries)
        self._cache = OrderedDict()

    def _indices(self, pose):
        if pose in self._cache:
            self._cache.move_to_end(pose)
            return self._cache[pose]
        height,width = self.shape
        x0,y0 = pose
        rays = []
        angle = 0.
        increment = 0.5 / 180 * np.pi
        while angle < 2 * np.pi:
            x1 = int(np.round(x0 + np.cos(angle)*self.radius_cells))
            y1 = int(np.round(y0 + np.sin(angle)*self.radius_cells))
            dx,dy = abs(x1-x0),abs(y1-y0)
            x,y = x0,y0
            error = dx-dy
            x_inc,y_inc = (1 if x1>x0 else -1),(1 if y1>y0 else -1)
            dx *= 2; dy *= 2
            ray = []
            while 0 <= x < width and 0 <= y < height:
                if x == x1 and y == y1:
                    break
                ray.append(y*width+x)
                if error > 0:
                    x += x_inc; error -= dy
                else:
                    y += y_inc; error += dx
            rays.append(ray)
            angle += increment
        sentinel = height*width
        indices = np.full((len(rays),max(map(len,rays),default=0)),sentinel,dtype=np.int64)
        for i,ray in enumerate(rays): indices[i,:len(ray)] = ray
        indices.flags.writeable = False
        self._cache[pose] = indices
        if len(self._cache) > self.max_entries: self._cache.popitem(last=False)
        return indices

    def _single(self, free_with_sentinel, pose):
        indices = self._indices(pose)
        prefix_free = np.logical_and.accumulate(free_with_sentinel[indices],axis=1)
        visible = np.zeros(np.prod(self.shape,dtype=int),dtype=bool)
        visible[indices[prefix_free]] = True
        return visible

    def visible_free(self, map_array, poses_cells, unknown_as_free=False):
        """Completed map에서 모든 pose의 FREE observation union [H,W].

        Pose 안전성은 여기서 판정하지 않으며 plan_bounds는 historical FREE를 요구한다.
        """
        if not isinstance(unknown_as_free,(bool,np.bool_)):
            raise ValueError('unknown_as_free must be boolean')
        observed = _map(map_array,self.shape)
        poses = _poses(poses_cells,self.shape)
        free = observed != OCCUPIED if unknown_as_free else observed == FREE
        padded = np.append(free.ravel(),False)
        visible = np.zeros(free.size,dtype=bool)
        for pose in dict.fromkeys(poses): visible |= self._single(padded,pose)
        return visible.reshape(self.shape)


def plan_bounds(historical_map, observed_map, plans_cells, cell_size, cache):
    """고정 plan별 [lower,upper] historical 신규 FREE area, shape [N,2].

    현재 이미 알려진 cell도 해당 candidate가 실제로 볼 수 있는 경우만 포함한다.
    Historical map의 알려진 상태는 이후 변경되면 안 되며 모든 pose는 그 지도에서
    FREE여야 한다. 같은 pose와 overlapping visibility는 한 번만 계산한다.
    """
    if not isinstance(cache,RayCache): raise ValueError('cache must be a RayCache')
    cell_size = _positive_real(cell_size,'cell_size')
    historical = _map(historical_map,cache.shape)
    observed = _map(observed_map,cache.shape)
    known = historical != UNKNOWN
    if np.any(observed[known] != historical[known]):
        raise ValueError('observed_map changes previously known occupancy')
    try: plans = [_poses(plan,cache.shape) for plan in plans_cells]
    except TypeError as exc: raise ValueError('plans_cells must be a nonempty sequence of plans') from exc
    if not plans: raise ValueError('plans_cells must contain at least one plan')
    unique_poses = list(dict.fromkeys(pose for plan in plans for pose in plan))
    if any(historical[y,x] != FREE for x,y in unique_poses):
        raise ValueError('every plan pose must be FREE in the historical map')
    original_unknown = (historical == UNKNOWN).ravel()
    if not original_unknown.any(): return np.zeros((len(plans),2),dtype=np.float64)
    low_free = np.append((observed == FREE).ravel(),False)
    high_free = np.append((observed != OCCUPIED).ravel(),False)
    # Compact bitsets prevent a full map copy per plan and union repeated poses.
    views = {pose:tuple(np.packbits(cache._single(mask,pose)[original_unknown])
                       for mask in (low_free,high_free)) for pose in unique_poses}
    counts = []
    for plan in plans:
        counts.append([int(_POPCOUNT[np.bitwise_or.reduce([views[p][side] for p in plan])].sum())
                       for side in (0,1)])
    result = np.asarray(counts,dtype=np.float64)*(cell_size*cell_size)
    if not np.isfinite(result).all(): raise ValueError('cell_size produces nonfinite area')
    return result


def utility_preferences(bounds, costs, gain_weight=.01, margin=0):
    """Return [i,j] iff lower utility(i) > upper utility(j) + margin.

    costs는 각 고정 plan의 이미 알려진 비용이며 unknown risk prediction이 아니다.
    gain_weight>=0와 margin>=0. 반환값은 엄격한 pairwise preference이며 policy가 아니다.
    """
    gain_weight = _positive_real(gain_weight,'gain_weight',allow_zero=True)
    margin = _positive_real(margin,'margin',allow_zero=True)
    bounds = np.asarray(bounds,dtype=np.float64)
    costs = np.asarray(costs,dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError('bounds must have nonempty shape [N,2]')
    if (costs.shape != (len(bounds),) or not np.isfinite(bounds).all()
            or not np.isfinite(costs).all() or np.any(costs < 0)
            or np.any(bounds < 0) or np.any(bounds[:,0] > bounds[:,1])):
        raise ValueError('bounds and costs must be finite nonnegative and ordered')
    lower = gain_weight*bounds[:,0]-costs
    upper = gain_weight*bounds[:,1]-costs
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('nonfinite utility')
    return lower[:,None] > upper[None,:]+margin
