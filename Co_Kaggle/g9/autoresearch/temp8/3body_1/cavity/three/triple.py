"""Finite-bearing triple refill with full continuous-center SAT disjunctions.

A pairwise support failure is a valid negative gate. Passing pairwise support
is NOT a triple witness; a joint MILP must satisfy all three pairs and every
mobile-to-frozen obstacle. All certificates here are numerical.
"""
from itertools import combinations, combinations_with_replacement
import time, warnings
from collections import Counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from cavity import half, normals, menus, free_sets
PAD = 8e-09
TOL = 1e-09

def calc_normals(a, b):
    v = normals(a, b)
    z = np.arctan2(v[:, 1], v[:, 0])
    return (v, (half(z - a) + half(z - b)) * (1 + PAD))

def feasible(f, angles, clouds, seconds=2.0):
    n = len(angles)
    p = len(angles) * 2
    low = np.concatenate([q.min(axis=0) - TOL for q in clouds])
    up = np.concatenate([q.max(axis=0) + TOL for q in clouds])
    binary = []
    rows = []
    cols = []
    vals = []
    lb = []
    hi = []
    branch = 0
    fixed_rows = 0

    def add(inds, coeffs, l=-np.inf, u=np.inf):
        rows.extend([len(lb)] * len(inds))
        cols.extend(inds)
        vals.extend(coeffs)
        lb.append(l)
        hi.append(u)

    def relation(i, j, obs=None):
        nonlocal branch, p, fixed_rows
        a = angles[i]
        b = angles[j] if j is not None else obs[2]
        u, s = calc_normals(a, b)
        ii = [2 * i, 2 * i + 1]
        jj = [2 * j, 2 * j + 1] if j is not None else []
        inds = ii + jj
        # Any actual feasible center is in the convex hull of its free-space arrangement
        # vertices. Use its support to prune faces, not to assert the hull is a free region.
        proj = clouds[i] @ u.T
        mx = proj.max(axis=0)
        mn = proj.min(axis=0)
        if j is not None:
            proj2 = clouds[j] @ u.T
            mx = mx - proj2.min(axis=0)
            mn = mn - proj2.max(axis=0)
            rhs = s
        else:
            rhs = s + obs[:2] @ u.T
        possible = np.flatnonzero(mx >= rhs - TOL)
        if not len(possible):
            return False
        certain = np.flatnonzero(mn >= rhs + TOL)
        if len(certain):
            possible = certain[:1]
        if len(possible) == 1:
            k = possible[0]
            co = np.r_[u[k], -u[k]] if j is not None else u[k]
            # Skip only if the actual LP bounds imply it, independent of free-set hull.
            if np.where(co >= 0, co * low[inds], co * up[inds]).sum() < rhs[k]:
                add(inds, co, l=rhs[k])
                fixed_rows += 1
            return True
        blocks = []
        branch += 1
        for k in possible:
            co = np.r_[u[k], -u[k]] if j is not None else u[k]
            relaxed = np.where(co >= 0, co * low[inds], co * up[inds]).sum()
            M = max(0.0, rhs[k] - relaxed) + TOL
            add(inds + [p], np.r_[co, -M], l=rhs[k] - M)
            blocks.append(p)
            binary.append(p)
            p += 1
        add(blocks, np.ones(len(blocks)), l=1)
        return True
    for i, j in combinations(range(n), 2):
        if not relation(i, j):
            return ({'status': 'pair_support_rejected_numeric'}, None)
        if abs(angles[i] - angles[j]) < 1e-13:
            add([2 * i, 2 * j], [1.0, -1.0], u=0.0)
    for i in range(n):
        # Broad-phase distance to each axis-aligned center box: the circumradii
        # sum is sqrt(2), so distant frozen tiles cannot bind an actual center.
        pos = f[:, :2]
        dd = np.maximum(0, np.maximum(low[2 * i:2 * i + 2] - pos, pos - up[2 * i:2 * i + 2]))
        near = np.flatnonzero((dd * dd).sum(axis=1) <= 2 * (1 + PAD) ** 2 + 1e-07)
        for j in near:
            if not relation(i, None, f[j]):
                return ({'status': 'obstacle_support_rejected_numeric'}, None)
    nb = len(binary)
    mm = coo_matrix((vals, (rows, cols)), shape=(len(lb), p)).tocsc()
    bnd = Bounds(np.r_[low, np.zeros(nb)], np.r_[up, np.ones(nb)])
    bint = np.r_[np.zeros(len(low)), np.ones(nb)]
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        sol = milp(c=np.zeros(p), integrality=bint, bounds=bnd, constraints=LinearConstraint(mm, lb, hi), options={'threads': 1, 'time_limit': seconds, 'mip_feasibility_tolerance': 1e-09, 'primal_feasibility_tolerance': 1e-09})
    status = {0: 'highs_witness_pending_check', 1: 'limited_unknown', 2: 'highs_infeasible_numeric'}.get(sol.status, 'solver_error_unknown')
    stats = {'status': status, 'highs_status': int(sol.status), 'binaries': nb, 'disjunctions': branch, 'rows': len(lb), 'seconds': time.perf_counter() - t, 'nodes': getattr(sol, 'mip_node_count', None)}
    if sol.x is None:
        return (stats, None)
    return (stats, np.c_[sol.x[:2 * n].reshape(-1, 2), angles])

def solve(f, L, angles, seconds=1.0, verify=None, stop_on_first=True):
    points = free_sets(menus(f, angles, L, pad=PAD), None)
    states = Counter()
    total = 0
    time_limit = 0
    nmilp = 0
    maxbin = 0
    max_elapsed = 0
    decision = None
    first = None
    pre = None
    pair_passing = 0
    for ids in combinations_with_replacement(range(len(angles)), 3):
        total += 1
        selected = [points[k] for k in ids]
        if not all(map(len, selected)):
            states['no_free_center_numeric'] += 1
            continue
        r, p = feasible(f, angles[list(ids)], selected, seconds)
        s = r['status']
        nmilp += int('highs_status' in r)
        pair_passing += int(s not in ['pair_support_rejected_numeric'])
        maxbin = max(maxbin, r.get('binaries', 0))
        max_elapsed = max(max_elapsed, r.get('seconds', 0))
        if p is not None and verify is not None:
            c = verify(p)
            okay = all((v['reason'] == 'ok' and float(v['side']) <= L + 1e-08 for v in c.values()))
            s = 'v20_all_routes_witness' if okay else 'numeric_witness_rejected'
            if okay and first is None:
                decision = p.tolist()
                pre = c
                first = r
        states[s] += 1
        if first and stop_on_first:
            break
    return {'considered': total, 'by_status': dict(states), 'milp_calls': nmilp, 'pairwise_support_passed': pair_passing, 'max_binary_vars': maxbin, 'max_milp_seconds': max_elapsed, 'witness_poses': decision, 'witness_v20': pre, 'witness_milp': first}
