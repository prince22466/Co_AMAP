"""Compact upright rows along one axis with fixed tilted squares."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .polish import add_clearance, half_extent, normalize, pair_geometry, spans


GAP = 2e-9


class AxisModel:
    def __init__(self, source, axis, trust=0.05):
        self.source = source
        self.axis = axis
        self.coordinate = source[:, axis]
        self.extent = half_extent(source[:, 2])
        movable = source[:, 2] == 0
        self.lower = np.where(movable, np.maximum(-trust, self.extent - self.coordinate), 0)
        self.upper = np.where(movable, trust, 0)
        self.edges = [[] for _ in source]
        self.order = np.argsort(self.coordinate, kind="stable")
        i, j, _, _, ax, ay, dot, _, support = pair_geometry(source, np.sqrt(2) + 2 * trust + 1e-6)
        best = np.argmax(np.abs(dot), axis=1)
        projection = dot[np.arange(len(i)), best]
        vector = (ax if axis == 0 else ay)[np.arange(len(i)), best]
        vector *= np.where(projection >= 0, 1, -1)
        required = support + GAP - np.abs(projection)
        for a, b, coefficient, needed in zip(i, j, vector, required, strict=True):
            if not (movable[a] or movable[b]):
                continue
            if coefficient == 0:
                if needed > 0:
                    raise ValueError("Fixed separating face lacks the required clearance")
                continue
            if movable[a] and movable[b]:
                parent, child = (a, b) if coefficient > 0 else (b, a)
                if self.coordinate[parent] >= self.coordinate[child]:
                    raise ValueError("The separating face does not define an increasing coordinate order")
                self.edges[parent].append((child, needed / abs(coefficient)))
            else:
                node = a if movable[a] else b
                slope = -coefficient if movable[a] else coefficient
                bound = needed / slope
                if slope > 0:
                    self.lower[node] = max(self.lower[node], bound)
                else:
                    self.upper[node] = min(self.upper[node], bound)

    def solve(self):
        # All edges point along the original coordinate order, so one pass is enough.
        positions = self.lower.copy()
        for parent in self.order:
            for child, minimum in self.edges[parent]:
                positions[child] = max(positions[child], positions[parent] + minimum)
        if np.any(positions > self.upper + 1e-10):
            return None
        proposal = self.source.copy()
        proposal[:, self.axis] += positions
        return proposal

    def compare_highs(self):
        count = len(self.coordinate)
        rows, columns, coefficients, rhs = [], [], [], []
        for parent, edges in enumerate(self.edges):
            for child, minimum in edges:
                rows.extend((len(rhs), len(rhs)))
                columns.extend((parent, child))
                coefficients.extend((1, -1))
                rhs.append(-minimum)
        for index, edge in enumerate(self.coordinate + self.extent):
            rows.extend((len(rhs), len(rhs)))
            columns.extend((index, count))
            coefficients.extend((1, -1))
            rhs.append(-edge)
        matrix = coo_matrix((coefficients, (rows, columns)), shape=(len(rhs), count + 1)).tocsc()
        return linprog(np.r_[np.zeros(count), 1.0], A_ub=matrix, b_ub=rhs,
                       bounds=[*zip(self.lower, self.upper), (0, None)], method="highs-ds",
                       options={"primal_feasibility_tolerance": 1e-9})


def quality(pose):
    return tuple(sorted(spans(pose), reverse=True))


def reflow(pose, snap=0.0):
    start = normalize(pose)
    start[np.abs(start[:, 2]) <= snap, 2] = 0
    start = add_clearance(normalize(start))
    if start is None:
        return pose, []
    best = start
    steps = []
    for axis, mirror in ((0, False), (1, False), (0, True), (1, True)) * 2:
        basis = best.copy()
        if mirror:
            basis[:, axis] *= -1
            basis[:, 2] *= -1
        basis = normalize(basis)
        timer = perf_counter()
        proposal = AxisModel(basis, axis).solve()
        elapsed = perf_counter() - timer
        if proposal is not None and mirror:
            proposal[:, axis] *= -1
            proposal[:, 2] *= -1
        safe = None if proposal is None else add_clearance(normalize(proposal))
        if safe is not None and quality(safe) < quality(best):
            best = safe
        steps.append((axis, mirror, elapsed, *quality(best)))
    return (best if quality(best) < quality(pose) else pose), steps
