"""Generate square centers from intersections of two contact boundaries."""

from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from autoresearch.common.polish import half_extent


def corners(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) @ np.array([[c, s], [-s, c]])


@lru_cache(maxsize=256)
def collision_polygon(angle, other):
    offsets = (corners(angle)[:, None, :] + corners(other)[None, :, :]).reshape(-1, 2)
    return offsets[ConvexHull(offsets).vertices] * (1 + 3e-9)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def boundary_crossings(a, b):
    ra, rb = np.roll(a, -1, axis=0) - a, np.roll(b, -1, axis=0) - b
    delta = b[None, :, :] - a[:, None, :]
    det = cross(ra[:, None, :], rb[None, :, :])
    valid = np.abs(det) > 1e-12
    safe_det = np.where(valid, det, 1.0)
    ua = cross(delta, rb[None, :, :]) / safe_det
    ub = cross(delta, ra[:, None, :]) / safe_det
    valid &= (ua >= -1e-10) & (ua <= 1 + 1e-10) & (ub >= -1e-10) & (ub <= 1 + 1e-10)
    i, j = np.nonzero(valid)
    return a[i] + ua[i, j, None] * ra[i]


def centers_at_contacts(pose, center, radius, length, angles):
    close = (np.abs(pose[:, :2] - center) <= radius + np.sqrt(2)).all(axis=1)
    neighboring = pose[close]
    pairs = cKDTree(neighboring[:, :2]).query_pairs(2 * np.sqrt(2) + 1e-8, output_type="ndarray")
    for angle in angles:
        extent = float(half_extent(angle)) + 2e-9
        lo = np.maximum(center - radius, extent)
        hi = np.minimum(center + radius, length - extent)
        if np.any(hi < lo):
            continue
        window = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
        obstacles = [collision_polygon(float(angle), float(t[2])) + t[:2] for t in neighboring]
        points = [window]
        for boundary in obstacles:
            points.extend((boundary, boundary_crossings(boundary, window)))
        for i, j in pairs:
            points.append(boundary_crossings(obstacles[i], obstacles[j]))
        xy = np.concatenate(points)
        inside = ((xy >= lo - 1e-11) & (xy <= hi + 1e-11)).all(axis=1)
        xy = np.clip(xy[inside], lo, hi)
        yield np.column_stack((xy, np.full(len(xy), angle)))


def contact_angles(local):
    angles, counts = np.unique(np.round(local[:, 2], 7), return_counts=True)
    dominant = angles[np.argsort(-counts)[:3]]
    return np.unique(np.r_[0., -np.pi / 4, dominant, -dominant,
                            dominant[np.abs(dominant) > 0.04] + 0.045,
                            dominant[np.abs(dominant) > 0.04] - 0.045])
