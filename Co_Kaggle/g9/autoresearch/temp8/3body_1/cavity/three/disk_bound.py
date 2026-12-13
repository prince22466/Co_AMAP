"""Outer, all-bearing necessary condition for three unit square centers.

A unit square contains the radius-1/2 disk. Retain every grid cell that might
hold such a disk clear of each frozen oriented square. Build an edge only when
some center pair in the two cells could be >=1 apart. A triple needs a triangle.
No triangle is a numerical exclusion; a triangle need not be a genuine packing.
"""
import numpy as np
from scipy.spatial import cKDTree

def bound(f, L, step=0.08):
    n = int(np.ceil((L - 1) / step))
    width = (L - 1) / n
    z = np.arange(n) * width + 0.5 + width / 2
    pt = np.stack(np.meshgrid(z, z), axis=-1).reshape(-1, 2)
    reach = width * np.sqrt(0.5)
    t = cKDTree(pt).sparse_distance_matrix(cKDTree(f[:, :2]), np.sqrt(0.5) + 0.5 + reach, output_type='ndarray')
    i = t['i']
    j = t['j']
    d = pt[i] - f[j, :2]
    a = f[j, 2]
    co = np.cos(a)
    si = np.sin(a)
    u = np.maximum(0, abs(d[:, 0] * co + d[:, 1] * si) - 0.5)
    v = np.maximum(0, abs(-d[:, 0] * si + d[:, 1] * co) - 0.5)
    # Distance to a convex obstacle is 1-Lipschitz throughout the cell. Leave
    # 1e-9 in favor of a putative packing; an exact certificate would need intervals.
    eliminated = np.unique(i[np.hypot(u, v) + reach < 0.5 - 1e-09])
    good = np.ones(len(pt), bool)
    good[eliminated] = False
    points = pt[good]
    if len(points) > 4000:
        return {'width': width, 'cells': len(points), 'status': 'resource_cap_unknown'}
    dxy = np.abs(points[:, None, :] - points[None, :, :]) + width
    adjacency = (dxy * dxy).sum(axis=2) >= (1 - 1e-09) ** 2
    np.fill_diagonal(adjacency, False)
    pairs = np.column_stack(np.where(np.triu(adjacency, 1)))
    tri = None
    for a, b in pairs:
        ks = np.flatnonzero(adjacency[a] & adjacency[b])
        if len(ks):
            tri = points[[a, b, ks[0]]].tolist()
            break
    return {'width': width, 'cells': len(points), 'edges': len(pairs), 'status': 'triangle_unresolved' if tri else 'no_triangle_numeric', 'example_cell_centers': tri}
