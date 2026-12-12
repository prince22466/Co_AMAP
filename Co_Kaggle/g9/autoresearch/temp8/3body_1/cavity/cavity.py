"""Continuous two-tile refill for a finite bearing menu, sharing work over all one-tile ejections.

No existing center candidates are used. See README for the extremum argument.
All geometry here is numerical; use the pinned evaluator to certify output.
"""
from itertools import combinations_with_replacement
import math
import numpy as np
from scipy.spatial import cKDTree
PAD = 3e-07
TOL = 1e-10

def half(t):
    return (np.abs(np.cos(t)) + np.abs(np.sin(t))) / 2

def normals(a, b):
    z = np.r_[a, b] + np.arange(4)[:, None] * np.pi / 2
    v = np.stack([np.cos(z.ravel()), np.sin(z.ravel())], axis=1)
    order = np.argsort(np.mod(np.arctan2(v[:, 1], v[:, 0]) + 1e-13, 2 * np.pi))
    v = v[order]
    return v[np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1) > 1e-11]

def polygon(a, b, pad, size=1.0):
    # Minkowski sum built from unit-square edges, not near-parallel line intersections.
    z = np.r_[a + np.arange(4) * np.pi / 2, b + np.arange(4) * np.pi / 2]
    order = np.argsort(np.mod(z + 1e-13, 2 * np.pi))
    scale = np.repeat([size, 1.0], 4)[order]
    z = z[order]
    e = np.c_[np.cos(z), np.sin(z)] * ((1 + pad) * scale[:, None])
    v = np.r_[[[0, 0]], np.cumsum(e[:-1], axis=0)]
    v -= (v.min(axis=0) + v.max(axis=0)) / 2
    return v

def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

def intersections(p, q):
    # p,q are matched polygons in batches; p.shape = (B,M,2), q may broadcast.
    po = p[:, :, None, :]
    qo = q[:, None, :, :]
    a = (np.roll(p, -1, axis=1) - p)[:, :, None, :]
    b = (np.roll(q, -1, axis=1) - q)[:, None, :, :]
    w = qo - po
    den = cross(a, b)
    ok = np.abs(den) > 1e-13
    den = np.where(ok, den, 1.0)
    t = cross(w, b) / den
    u = cross(w, a) / den
    return (po + t[..., None] * a)[ok & (t >= -TOL) & (u >= -TOL) & (t <= 1 + TOL) & (u <= 1 + TOL)]

def vertices(fixed, a, L, pad=PAD, size=1.0):
    """Return all center vertices with zero blockers or exactly one fixed blocker, tagged by row."""
    n = len(fixed)
    w = size * half(a) + pad
    h = L - w
    if h < w:
        return (np.empty((0, 2)), np.empty(0, dtype=int))
    box = np.array([[[w, w], [h, w], [h, h], [w, h]]])
    pp = [box[0]]
    if n:
        cache = {}
        polys = []
        for x, y, b in fixed:
            if b not in cache:
                cache[b] = polygon(a, b, pad, size)
            polys.append(cache[b] + [x, y])
        polys = np.stack(polys)
        pp.append(polys.reshape(-1, 2))
        pp.append(intersections(polys, box))
        tree = cKDTree(fixed[:, :2])
        pairs = tree.query_pairs((size + 1) * math.sqrt(2) * (1 + pad) + TOL, output_type='ndarray')
        for i in range(0, len(pairs), 800):
            v = pairs[i:i + 800]
            pp.append(intersections(polys[v[:, 0]], polys[v[:, 1]]))
    pts = np.concatenate(pp)
    pts = pts[((pts >= w - TOL) & (pts <= h + TOL)).all(axis=1)]
    # Exact floating point duplicates are harmless; retaining near-duplicates avoids erasing tiny cavities.
    pts = np.unique(pts, axis=0)
    tag = np.full(len(pts), -1, dtype=int)
    if n and len(pts):
        k = cKDTree(pts).sparse_distance_matrix(tree, (size + 1) * math.sqrt(0.5) * (1 + pad) + TOL, output_type='ndarray')
        i = k['i']
        j = k['j']
        d = pts[i] - fixed[j, :2]
        b = fixed[j, 2]
        ca = np.cos(a)
        sa = np.sin(a)
        cb = np.cos(b)
        sb = np.sin(b)
        g = half(a - b)
        ma = np.maximum(abs(d[:, 0] * ca + d[:, 1] * sa), abs(d[:, 0] * sa - d[:, 1] * ca)) - (0.5 * size + g) * (1 + pad)
        mb = np.maximum(abs(d[:, 0] * cb + d[:, 1] * sb), abs(d[:, 0] * sb - d[:, 1] * cb)) - (0.5 + size * g) * (1 + pad)
        inside = np.maximum(ma, mb) < -TOL
        count = np.bincount(i[inside], minlength=len(pts))
        tag[i[inside]] = j[inside]
        tag[count > 1] = -2
    keep = tag >= -1
    return (pts[keep], tag[keep])

def menus(fixed, angles, L, pad=PAD, size=1.0):
    return [vertices(fixed, a, L, pad, size) for a in angles]

def joint(cloud, angles, deletion=None, pad=PAD, other=None, sizes=(1.0, 1.0)):
    """Find best separating-axis margin; -inf means at least one cloud in every pair was empty."""
    sets = free_sets(cloud, deletion)
    second = sets if other is None else free_sets(other, deletion)
    best = -math.inf
    pose = None
    evaluated = 0
    pairs = combinations_with_replacement(range(len(angles)), 2) if other is None else ((i, j) for i in range(len(angles)) for j in range(len(angles)))
    for i, j in pairs:
        A = sets[i]
        B = second[j]
        if not len(A) or not len(B):
            continue
        a = angles[i]
        b = angles[j]
        U = normals(a, b)
        theta = np.arctan2(U[:, 1], U[:, 0])
        ap = A @ U.T
        bp = B @ U.T
        idx = np.arange(len(U))
        ia = ap.argmax(axis=0)
        ib = bp.argmin(axis=0)
        ds = ap[ia, idx] - bp[ib, idx] - (sizes[0] * half(theta - a) + sizes[1] * half(theta - b)) * (1 + pad)
        k = int(ds.argmax())
        evaluated += 1
        if ds[k] > best:
            best = float(ds[k])
            pose = np.array([[*A[ia[k]], a], [*B[ib[k]], b]])
    return (best, pose, evaluated)

def free_sets(cloud, deletion):
    return [v[t == -1 if deletion is None else (t == -1) | (t == deletion)] for v, t in cloud]
