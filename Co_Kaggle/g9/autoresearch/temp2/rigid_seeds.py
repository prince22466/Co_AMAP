"""Perturb contacting groups while preserving their internal tile geometry."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from autoresearch.common.polish import pair_geometry


def contacting_groups(pose):
    n = len(pose)
    i, j, _, _, _, _, projections, relative, support = pair_geometry(pose, 1.415)
    folded = (relative + np.pi/4) % (np.pi/2) - np.pi/4
    touching = (np.abs(folded) <= 0.002) & (np.max(np.abs(projections), axis=1) <= support + 0.0004)
    edges = coo_matrix((np.ones(int(touching.sum())), (i[touching], j[touching])), shape=(n, n)).tocsr()
    count, membership = connected_components(edges, directed=False)
    groups = []
    for label in range(count):
        group = np.flatnonzero(membership == label)
        if 4 <= len(group) < n:
            groups.append(group)
        if len(group) >= 12:
            angle = pose[group[0], 2]
            for axis in (np.array((np.cos(angle), np.sin(angle))),
                         np.array((-np.sin(angle), np.cos(angle)))):
                coordinates = pose[group, :2] @ axis
                split = coordinates >= np.median(coordinates)
                for part in (group[split], group[~split]):
                    if len(part) >= 4:
                        groups.append(part)
    return groups


def rigid_layouts(origins, count, rng):
    families, poses = map(list, zip(*origins, strict=True))
    clusters = [contacting_groups(pose) for pose in poses]
    for seed in range(count - len(origins)):
        index = seed % len(origins)
        origin, parent = origins[index]
        groups = clusters[index]
        if not groups:
            near = parent[:, :2] - parent[rng.integers(len(parent)), :2]
            group = np.argsort(np.linalg.norm(near, axis=1))[:8]
        else:
            group = groups[rng.integers(len(groups))]
        proposal = parent.copy()
        positions = proposal[group, :2]
        center = positions.mean(axis=0)
        angle = rng.uniform(-0.08, 0.08) / max(1.0, np.sqrt(np.linalg.norm(positions-center, axis=1).max()))
        c, s = np.cos(angle), np.sin(angle)
        orientation = parent[group[0], 2] + rng.choice((0.0, np.pi/2))
        shift = rng.uniform(-0.34, 0.34) * np.array((np.cos(orientation), np.sin(orientation)))
        proposal[group, :2] = (positions-center) @ np.array(((c, s), (-s, c))) + center + shift
        proposal[group, 2] += angle
        families.append(f"{origin}/rigid_group")
        poses.append(proposal)
    return families, poses
