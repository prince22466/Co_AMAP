"""Preload the globally deformable exterior while a selected interface is open."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from refit import separating_axes, checks
from cavity import half

def preload(p, deleted, inc, optimistic):
    n = len(p)
    keep = np.array(sorted(set(range(n)) - set(deleted)), int)
    z = p[keep]
    m = len(z)
    i, j = np.triu_indices(m, 1)
    u, H = separating_axes(z, i, j)
    k = len(i)
    pos = z[:, :2].ravel()
    hh = np.repeat(half(z[:, 2]), 2)
    R = 0.6
    scale = inc - max(inc - 0.05, optimistic + 2e-06)
    trials = []
    # Model retained tiles without overlap: every retained pair preserves one
    # actual separating face, not just the touching edges used by the screen.
    a = np.r_[np.arange(k).repeat(4), np.arange(k, k + 2 * m).repeat(2), np.arange(k + 2 * m, k + 4 * m).repeat(2)]
    b = np.r_[np.c_[2 * i, 2 * i + 1, 2 * j, 2 * j + 1].ravel(), np.c_[np.arange(2 * m), np.full(2 * m, 2 * m)].ravel(), np.c_[np.arange(2 * m), np.full(2 * m, 2 * m)].ravel()]
    v = np.r_[np.c_[-u, u].ravel(), np.tile([1, -1], 2 * m), np.tile([-1, -1], 2 * m)]
    M = coo_matrix((v, (a, b)), shape=(k + 4 * m, 2 * m + 1)).tocsc()
    pad = 3e-07 if optimistic < inc - 0.01 else 1e-08
    rhs = np.r_[-H - pad, pos, -pos]
    for gain in [max(scale, 0), max(scale, 0) / 2, max(scale, 0) / 4, 0.0]:
        L = inc - gain + 2e-06
        lo = np.maximum(hh + pad, pos - R)
        hi = np.minimum(L - hh - pad, pos + R)
        r = linprog(np.r_[np.zeros(2 * m), 1], A_ub=M, b_ub=rhs, bounds=[*zip(lo, hi), (0, R)], method='highs', options={'primal_feasibility_tolerance': 1e-09})
        trials.append(r.message)
        if r.success:
            break
    if not r.success:
        return (p.copy(), {'status': 'no_seed', 'messages': trials})
    q = p.copy()
    q[keep, :2] = r.x[:-1].reshape(-1, 2)
    delta = q[keep, :2] - p[keep, :2]
    # Distance-weighted extension only supplies missing centers' initial guesses.
    # The objective immediately recomputes all separating axes and walls.
    for t in deleted:
        d = np.linalg.norm(p[t, :2] - p[keep, :2], axis=1)
        idx = np.argsort(d)[:5]
        weights = 1 / d[idx] ** 2
        q[t, :2] += np.average(delta[idx], axis=0, weights=weights)
    return (q, {'status': 'retained_full_pair_LP_ok', 'retained_v20': checks(q[keep]), 'driven_side': L, 'room_used': inc - L, 'retained_n': m, 'max_displacement_per_coordinate': r.x[-1], 'messages': trials})
