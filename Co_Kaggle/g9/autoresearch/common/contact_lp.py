"""Fixed-angle packing LPs and selectable separating faces."""

import math
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp
from scipy.sparse import coo_matrix, hstack, vstack

from .polish import add_clearance, half_extent, normalize, pair_geometry, spans


GAP = 5e-9


class Contacts:
    def __init__(self, source, trust):
        self.source = normalize(source)
        self.n = n = len(source)
        self.side = float(max(spans(self.source)))
        self.trust = trust
        i, j, _, _, ax, ay, dot, angles, support = pair_geometry(
            self.source, math.sqrt(2) + 2 * trust + 1e-6
        )
        rows = np.arange(len(i))
        rank = np.abs(dot) - support[:, None] - GAP
        primary = rank.argmax(axis=1)
        direction = np.where(dot >= 0, 1, -1)
        axes = np.stack((ax * direction, ay * direction), axis=2)
        primary_axes = axes[rows, primary]
        difference = axes[:, :, 0] * primary_axes[:, None, 1] - axes[:, :, 1] * primary_axes[:, None, 0]
        rank_other = np.where(np.abs(difference) > 1e-6, rank, -np.inf)
        alternate = rank_other.argmax(axis=1)

        motion = 2 * trust * np.abs(axes).sum(axis=2)
        relevant = rank[rows, primary] < motion[rows, primary]
        self.i, self.j = i[relevant], j[relevant]
        self.axis = primary_axes[relevant]
        self.other_axis = axes[rows, alternate][relevant]
        self.room = rank[rows, primary][relevant]
        self.other_room = rank_other[rows, alternate][relevant]
        self.motion = motion[rows, primary][relevant]
        self.other_motion = motion[rows, alternate][relevant]
        self.off_grid = np.abs(angles[relevant]) > 0.005
        self.switchable = self.other_room + self.other_motion >= 1e-9
        self.lower = np.r_[np.full(2 * n, -trust), -2 * trust]
        self.upper = np.r_[np.full(2 * n, trust), 2 * trust]
        self.cost = np.r_[np.zeros(2 * n), 1.0]
        self.walls, self.wall_room = self.wall_constraints()

    def wall_constraints(self):
        n = self.n
        indexes = np.arange(2 * n)
        positions = self.source[:, :2].T.ravel()
        extent = np.tile(half_extent(self.source[:, 2]), 2)
        rows = np.r_[indexes, 2 * n + indexes, 2 * n + indexes]
        cols = np.r_[indexes, indexes, np.full(2 * n, 2 * n)]
        values = np.r_[-np.ones(2 * n), np.ones(2 * n), -np.ones(2 * n)]
        matrix = coo_matrix((values, (rows, cols)), shape=(4 * n, 2 * n + 1)).tocsc()
        return matrix, np.r_[positions - extent, self.side - positions - extent]

    def pair_constraints(self, ids, axes):
        i, j = self.i[ids], self.j[ids]
        x, y = axes.T
        rows = np.tile(np.arange(len(ids)), 4)
        cols = np.r_[i, j, self.n + i, self.n + j]
        values = np.r_[x, -x, y, -y]
        return coo_matrix((values, (rows, cols)), shape=(len(ids), 2 * self.n + 1)).tocsc()

    def lp(self, seconds, switches=(), released=()):
        use_other = np.zeros(len(self.i), dtype=bool)
        use_other[list(switches)] = True
        use_pair = np.ones(len(self.i), dtype=bool)
        use_pair[list(released)] = False
        ids = np.flatnonzero(use_pair)
        axes = np.where(use_other[:, None], self.other_axis, self.axis)
        room = np.where(use_other, self.other_room, self.room)
        matrix = vstack((self.pair_constraints(ids, axes[ids]), self.walls), format="csc")
        options = {"time_limit": seconds, "primal_feasibility_tolerance": 1e-9, "threads": 1}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            return linprog(self.cost, A_ub=matrix, b_ub=np.r_[room[ids], self.wall_room],
                           bounds=np.column_stack((self.lower, self.upper)), method="highs-ds", options=options)

    def mixed(self, switches, seconds):
        pairs = np.arange(len(self.i))
        primary = self.pair_constraints(pairs, self.axis)
        alternate = self.pair_constraints(switches, self.other_axis[switches])
        width = len(switches)
        bits = np.arange(width)
        big_primary = self.motion[switches] - self.room[switches]
        big_other = self.other_motion[switches] - self.other_room[switches]
        relax_primary = coo_matrix((-big_primary, (switches, bits)), shape=(len(pairs), width))
        relax_other = coo_matrix((big_other, (bits, bits)), shape=(width, width))
        wall_bits = coo_matrix((len(self.wall_room), width))
        matrix = vstack((hstack((primary, relax_primary)), hstack((alternate, relax_other)),
                         hstack((self.walls, wall_bits))), format="csc")
        room = np.r_[self.room, self.other_room[switches] + big_other, self.wall_room]
        options = {"time_limit": seconds, "threads": 1, "mip_rel_gap": 0,
                   "mip_abs_gap": 1e-10, "mip_feasibility_tolerance": 1e-9}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, message="Unrecognized options.*")
            return milp(np.r_[self.cost, np.zeros(width)], integrality=np.r_[np.zeros(len(self.cost)), np.ones(width)],
                        bounds=Bounds(np.r_[self.lower, np.zeros(width)], np.r_[self.upper, np.ones(width)]),
                        constraints=LinearConstraint(matrix, -np.inf, room), options=options)

    def pick_switches(self, fixed, limit):
        ids = np.flatnonzero(self.switchable)
        tension = np.abs(fixed.ineqlin.marginals[:len(self.i)]) if fixed.success else np.zeros(len(self.i))
        weight = (0.001 + tension[ids]) * np.where(self.off_grid[ids], 9.0, 1.0)
        distance = self.room[ids] - self.other_room[ids]
        order = np.argsort(-(weight / (0.002 + distance)), kind="stable")
        return ids[order[:limit]]

    def choose_faces(self, selected, result):
        movement = result.x[:2 * self.n].reshape(2, self.n).T
        delta = movement[self.j[selected]] - movement[self.i[selected]]
        primary_gaps = self.room[selected] + (self.axis[selected] * delta).sum(axis=1)
        other_gaps = self.other_room[selected] + (self.other_axis[selected] * delta).sum(axis=1)
        return selected[other_gaps > primary_gaps + 1e-10]

    def realized(self, result):
        if result is None or result.x is None:
            return math.inf, None
        layout = self.source.copy()
        layout[:, :2] += result.x[:2 * self.n].reshape(2, self.n).T
        _, _, _, _, _, _, dot, _, support = pair_geometry(layout, 1.42)
        if (np.max(np.abs(dot), axis=1) - support < 2e-10).any():
            layout = add_clearance(layout)
            if layout is None:
                return math.inf, None
        return float(max(spans(layout))), normalize(layout)
