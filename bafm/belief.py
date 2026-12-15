"""Belief-only boundary: this module never receives an Env or a true map."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from classes.utils import get_cell_position_from_coords
from parameter import FREE, UNKNOWN, SENSOR_RANGE, FRONTIER_CELL_SIZE


def segment_safe(start, end, info, radius=0., clearance=None):
    """Conservative supercover via densely sampled cells and diagonal side cells."""
    cells = get_cell_position_from_coords(np.array([start, end]), info, check_negative=False)
    a, b = cells
    points = np.rint(np.linspace(a, b, max(2, int(np.max(np.abs(b-a))) * 4 + 1))).astype(int)
    check = set(map(tuple, points))
    for p, q in zip(points[:-1], points[1:]):
        if np.all(p != q):
            check.add((int(p[0]), int(q[1])))
            check.add((int(q[0]), int(p[1])))
    for x, y in check:
        if not (0 <= y < info.map.shape[0] and 0 <= x < info.map.shape[1]):
            return False
        if info.map[y, x] != FREE:
            return False
        if radius > 0:
            if clearance is None:
                clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1] * info.cell_size
            if clearance[y, x] < radius + info.cell_size * .5:
                return False
    return True


@lru_cache(maxsize=32768)
def _segment_cells(ax, ay, bx, by):
    """Cache geometry only: exactly segment_safe's directed integer-cell samples.

    Absolute endpoints preserve np.linspace/np.rint tie behavior. No occupancy,
    clearance, frame origin or safety decision is retained between map updates.
    """
    a, b = np.array([ax, ay]), np.array([bx, by])
    points = np.rint(np.linspace(a, b, max(2, int(np.max(np.abs(b-a))) * 4 + 1))).astype(int)
    p, q = points[:-1], points[1:]
    diagonal = np.all(p != q, axis=1)
    sides = np.concatenate((np.column_stack((p[diagonal, 0], q[diagonal, 1])),
                            np.column_stack((q[diagonal, 0], p[diagonal, 1]))))
    cells = np.unique(np.concatenate((points, sides)), axis=0)
    cells.flags.writeable = False
    return cells


def _graph_segment_mask(coords, rows, cols, info, radius, clearance):
    """Check every graph edge against the current map in one indexed pass."""
    if not len(rows):
        return np.empty(0, dtype=bool)
    node_cells = get_cell_position_from_coords(np.asarray(coords), info, check_negative=False).reshape(-1, 2)
    segments = [_segment_cells(*node_cells[i].tolist(), *node_cells[j].tolist())
                for i, j in zip(rows, cols)]
    starts = np.cumsum([0] + [len(cells) for cells in segments[:-1]])
    cells = np.concatenate(segments)
    x, y = cells.T
    inside = (x >= 0) & (y >= 0) & (x < info.map.shape[1]) & (y < info.map.shape[0])
    valid = np.zeros(len(cells), dtype=bool)
    valid[inside] = info.map[y[inside], x[inside]] == FREE
    if radius > 0:
        if clearance is None:
            clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1] * info.cell_size
        # Use the same rejection comparison as segment_safe, including equality.
        valid[inside] &= ~(clearance[y[inside], x[inside]] < radius + info.cell_size * .5)
    return np.logical_and.reduceat(valid, starts)


@dataclass
class Belief:
    features: np.ndarray
    coords: np.ndarray
    distances: np.ndarray
    paths: list
    frontiers: list
    segment_components: np.ndarray
    edge_distances: np.ndarray = None  # [first action, frontier] on the checked graph


def build_belief(manager, location, info, visits, max_frontiers=48, radius=.2, speed=1.):
    nodes = sorted((item.data for item in manager.nodes_dict.__iter__()), key=lambda n: tuple(n.coords))
    coords = np.array([n.coords for n in nodes])
    lookup = {tuple(p): i for i, p in enumerate(coords)}
    root = lookup[tuple(location)]
    clearance = distance_transform_edt(np.pad(info.map == FREE, 1))[1:-1, 1:-1] * info.cell_size
    candidate_rows, candidate_cols = [], []
    for i, node in enumerate(nodes):
        for p in node.neighbor_list:
            j = lookup.get(tuple(p))
            if j is not None and j != i:
                candidate_rows.append(i); candidate_cols.append(j)
    safe = _graph_segment_mask(coords, candidate_rows, candidate_cols, info, radius, clearance)
    rows, cols, weights = [], [], []
    for i, j, valid in zip(candidate_rows, candidate_cols, safe):
        if valid:
            rows.append(i); cols.append(j); weights.append(np.linalg.norm(coords[i]-coords[j]))
    graph = csr_matrix((weights, (rows, cols)), shape=(len(nodes), len(nodes)))
    dist, prev = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
    candidates = [i for i, n in enumerate(nodes) if n.utility > 0 and i != root and np.isfinite(dist[i])]
    # Stable cap based solely on belief; same cap for all frontier policies.
    candidates.sort(key=lambda i: (-nodes[i].utility / (1 + dist[i]), tuple(coords[i])))
    candidates = candidates[:max_frontiers]
    paths, feats, components, frontiers = [], [], [], []
    for i in candidates:
        route, j = [], i
        while j != root:
            route.append(coords[j].copy()); j = int(prev[j])
            if j < 0:
                raise RuntimeError('Disconnected predecessor chain')
        route.reverse(); paths.append(route)
        first = route[0]
        x, y = get_cell_position_from_coords(first, info)
        r = int(SENSOR_RANGE / info.cell_size)
        y0, y1 = max(0, y-r), min(info.map.shape[0], y+r+1)
        x0, x1 = max(0, x-r), min(info.map.shape[1], x+r+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        # Optimistic visible-area proxy, not observed gain; ignores unknown occlusion.
        gain = float(np.sum((info.map[y0:y1, x0:x1] == UNKNOWN) & ((xx-x)**2+(yy-y)**2 <= r*r))) * info.cell_size**2
        length = float(np.linalg.norm(first-location))
        risk = 1 / (1 + clearance[y, x])
        revisit = length if visits.get(edge_key(location, first), 0) else 0.
        comp = [gain, length, length/speed, risk, revisit]
        components.append(comp)
        feats.append([*( (coords[i]-location) / 100), gain/1000, dist[i]/100,
                      risk, revisit/20, nodes[i].utility/100, length/20])
        frontiers.append(set(nodes[i].observable_frontiers))
    # Reuse the Dijkstra rows. A first edge can end at a non-frontier node.
    all_dist = dijkstra(graph, directed=False, indices=candidates) if candidates else np.zeros((0, 0))
    pair = all_dist[:, candidates]
    edge_distances = all_dist[:, [lookup[tuple(path[0])] for path in paths]].T
    distances = np.zeros((len(candidates)+1, len(candidates)+1))
    if candidates:
        distances[0, 1:] = dist[candidates]; distances[1:, 0] = dist[candidates]; distances[1:, 1:] = pair
    return Belief(np.array(feats, dtype=np.float32).reshape(-1, 8), coords[candidates], distances,
                  paths, frontiers, np.array(components, dtype=np.float32).reshape(-1, 5), edge_distances)


def edge_key(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def safe_target(belief, first, location, info, radius):
    """Revalidate against latest map, then nearest feasible classical fallback."""
    order = [] if first is None or not 0 <= first < len(belief.paths) else [first]
    order += [int(i) for i in np.argsort(belief.distances[0, 1:]) if i not in order]
    for index in order:
        path = belief.paths[index]
        if path and all(segment_safe(a, b, info, radius) for a, b in zip([location]+path[:-1], path)):
            return np.array(path[0]), index, index != first
    return None, None, True
