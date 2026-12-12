"""Full-count compaction with a bounded discrete contact AND bearing neighborhood."""
import itertools, json, math, sys, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from cavity import half
from refit import checks, separating_axes
from transfer import read, length
from choose import align
PAD = 1e-08

def candidates(p, patch, mode, delta):
    am = []
    sel = set(patch)
    for i, ang in enumerate(p[:, 2]):
        if i not in sel or mode == 'old':
            v = [ang]
        elif mode == 'fixture':
            v = [ang, np.pi / 4]
        else:
            v = list(ang + np.deg2rad(np.array([0, -delta, -delta / 8, delta / 8, delta])))
        am.append(v)
    return [np.array(x) for x in am]

def solve(p, patch, am, face, target, rout, rin, seconds, cap=10):
    n = len(p)
    sel = set(patch)
    dim = 2 * n
    W = dim
    dim += 1
    lower = np.maximum(0.5 + PAD, p[:, :2] - np.array([rin if i in sel else rout for i in range(n)])[:, None])
    upper = np.minimum(target - 0.5 - PAD, p[:, :2] + np.array([rin if i in sel else rout for i in range(n)])[:, None])
    lb = np.r_[lower.ravel(), 0.0].tolist()
    ub = np.r_[upper.ravel(), target].tolist()
    integ = [0] * dim
    oldaxis = 0
    dynamic = 0
    available = 0
    discarded = 0
    contacts = 0
    rr = []
    cc = []
    dd = []
    rl = []
    rh = []
    ids = []
    groups = {}
    opens = Counter()

    def var(kind=1):
        nonlocal dim
        i = dim
        dim += 1
        lb.append(0)
        ub.append(1)
        integ.append(kind)
        return i

    def add(idx, data, lo=-np.inf, hi=np.inf):
        rr.extend([len(rl)] * len(idx))
        cc.extend(idx)
        dd.extend(data)
        rl.append(lo)
        rh.append(hi)
    for i, A in enumerate(am):
        if len(A) == 1:
            ids.append(None)
        else:
            choices = [var() for a in A]
            add(choices, [1.0] * len(A), lo=1, hi=1)
            ids.append(choices)
        for k in [0, 1]:
            v = half(A) + PAD
            if ids[i] is None:
                lb[2 * i + k] = max(lb[2 * i + k], v[0])
                add([2 * i + k, W], [1.0, -1.0], hi=-v[0])
            else:
                add([2 * i + k, *ids[i]], [1.0, *-v], lo=0)
                add([2 * i + k, W, *ids[i]], [1.0, -1.0, *v], hi=0.0)
    if np.any(np.array(lb) > np.array(ub)):
        return ({'status': 'empty_wall_bounds_numeric'}, None)
    R = max(rin, rout)
    ij = cKDTree(p[:, :2]).query_pairs(2 ** 0.5 * (1 + 2 * R) + 0.0001, output_type='ndarray')
    u0, h0 = separating_axes(p, *ij.T)
    for z, (i, j) in enumerate(ij):
        i, j = (int(i), int(j))
        a, b = (am[i], am[j])
        out = i not in sel and j not in sel
        hinds = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        sep = u0[z]
        del_lo = lower[i] - upper[j]
        del_hi = upper[i] - lower[j]
        if out or face == 'old':
            U = sep[None, :]
        else:
            aa = np.r_[a, b] + np.arange(4)[:, None] * np.pi / 2
            angles = aa.ravel()
            us = np.vstack([sep, np.c_[np.cos(angles), np.sin(angles)]])
            keep = []
            seen = set()
            for k, v in enumerate(us):
                key = tuple(np.round(v, 10))
                if key not in seen:
                    seen.add(key)
                    keep.append(k)
            U = us[keep]
        phi = np.arctan2(U[:, 1], U[:, 0])
        H1 = half(a[:, None] - phi)
        H2 = half(b[:, None] - phi)
        maxh = H1.max(axis=0) + H2.max(axis=0) + PAD
        minh = H1.min(axis=0) + H2.min(axis=0) + PAD
        maxproj = np.where(U >= 0, U * del_hi, U * del_lo).sum(axis=1)
        minproj = np.where(U >= 0, U * del_lo, U * del_hi).sum(axis=1)
        if np.any(minproj >= maxh + 1e-10):
            continue
        options = np.flatnonzero(maxproj >= minh - 1e-10)
        if not len(options):
            return ({'status': 'empty_axis_options_numeric', 'i': i, 'j': j}, None)
        if len(options) > cap:
            # Keep the original axis if possible; favor directions which currently
            # separate cleanly, plus the best representative of each 15° sector.
            merit = U @ (p[i, :2] - p[j, :2]) - minh
            rank = options[np.argsort(-merit[options], kind='stable')]
            ks = [0] if 0 in options else []
            bins = set()
            for k in rank:
                group = round(phi[k] / (np.pi / 12))
                if group not in bins and k not in ks and (len(ks) < cap):
                    ks.append(k)
                    bins.add(group)
            for k in rank:
                if k not in ks and len(ks) < cap:
                    ks.append(k)
            discarded += len(options) - len(ks)
            options = ks
        contacts += 1
        available += len(options)
        switch = []
        for k in options:
            v = U[k]
            cols = list(hinds)
            vals = [*v, *-v]
            right = PAD
            for g, H in [(i, H1), (j, H2)]:
                if ids[g] is None:
                    right += H[0, k]
                else:
                    # Remove a common projection from one-hot coefficients for conditioning.
                    c = H[0, k]
                    right += c
                    cols.extend(ids[g])
                    vals.extend(-(H[:, k] - c))
            if len(options) > 1:
                f = var()
                M = max(0.0, maxh[k] - minproj[k]) + 1e-08
                cols.append(f)
                vals.append(-M)
                right -= M
                switch.append(f)
            add(cols, vals, lo=right)
        if switch:
            add(switch, np.ones(len(switch)), lo=1, hi=1)
            dynamic += 1
            groups[i, j] = (np.array(options), switch, U)
    mat = coo_matrix((dd, (rr, cc)), shape=(len(rl), dim)).tocsc()
    c = np.zeros(dim)
    c[W] = 1.0
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        sol = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(mat, rl, rh), options={'threads': 1, 'time_limit': seconds, 'mip_rel_gap': 0.0, 'mip_feasibility_tolerance': 1e-09, 'primal_feasibility_tolerance': 1e-09, 'dual_feasibility_tolerance': 1e-09})
    s = {0: 'optimal_within_model_numeric', 1: 'limited_unknown', 2: 'infeasible_within_model_numeric'}.get(sol.status, 'error_unknown')
    rec = {'status': s, 'highs_status': int(sol.status), 'seconds': time.perf_counter() - t, 'nodes': getattr(sol, 'mip_node_count', None), 'dual_bound': getattr(sol, 'mip_dual_bound', None), 'binary_vars': int(sum(integ)), 'contact_choices': dynamic, 'candidate_axes_retained': available, 'axes_trimmed': discarded, 'pair_constraints': contacts, 'reach_patch': rin, 'reach_background': rout, 'n_patch': len(patch), 'n_movable_centers': len(p), 'orientation_choices_by_tile': {str(i): am[i].tolist() for i in patch}, 'side_upper_bound': target}
    if sol.x is None:
        return (rec, None)
    x = sol.x
    ang = [am[g][np.argmax(x[ids[g]])] if ids[g] is not None else am[g][0] for g in range(n)]
    q = np.c_[x[:2 * n].reshape(-1, 2), ang]
    dis = np.linalg.norm(q[:, :2] - p[:, :2], axis=1)
    changed = []
    for (i, j), (opts, F, axes) in groups.items():
        k = opts[np.argmax(x[F])]
        v = axes[k]
        axis0 = u0[np.where((ij[:, 0] == i) & (ij[:, 1] == j))[0][0]]
        turn = np.rad2deg(np.arccos(np.clip(v @ axis0, -1.0, 1.0)))
        oldphi = np.arctan2(axis0[1], axis0[0])
        oldmargin = axis0 @ (q[i, :2] - q[j, :2]) - half(q[i, 2] - oldphi) - half(q[j, 2] - oldphi)
        if oldmargin < -1e-07:
            changed.append({'i': i, 'j': j, 'angle_change_deg': float(turn), 'old_face_violated_by': float(-oldmargin)})
    rec.update(returned_objective=float(x[W]), changed_bearings=int((abs(q[:, 2] - p[:, 2]) > 1e-07).sum()), necessary_face_changes=changed, actual_max_patch_center_move=float(max(dis[patch])), actual_max_background_center_move=float(max(dis[list(set(range(n)) - sel)], default=0)))
    return (rec, q)
