"""Continuous square-capacity upper bound using guaranteed-interior point weights.

All geometric pruning and verification use integer/rational outward bounds.
LP is only a way to propose point weights, never a proof by solver status.
"""
import csv, json, math, sys, time, warnings
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.optimize import linprog
from certificate import trig, S, Q
PI = F(314159265359, 10 ** 11)
PI_HI = F(31415926536, 10 ** 10)

def maxproj(x, y, cs, upshift=0):
    c, s = cs
    return (np.maximum(abs(x * c + y * s), abs(-x * s + y * c)) + 2 * (abs(x) + abs(y)) + Q - 1) // Q + upshift

def domain(f, L, W, M):
    n = math.ceil(F(L, W))
    z = np.arange(n, dtype='int64') * W + W // 2
    D = math.ceil(S * (PI_HI / (4 * M) + F(1, 10 ** 9)))
    R = (708 * W + 999) // 1000
    cs = []
    masks = []
    cache = {}
    assert 0 < L < 32 * S and W % 2 == 0
    for k in range(M):
        a = PI * k / (2 * M)
        c, s = trig(a)
        cs.append((c, s))
        hb = S * (max(0, abs(c) - 2) + max(0, abs(s) - 2)) // (2 * Q) - (D + 1) // 2
        can = (z + W // 2 >= hb) & (L - z + W // 2 >= hb)
        ok = can[:, None] & can[None, :]
        for fx, fy, b in f:
            x, y = (math.floor(fx * S), math.floor(fy * S))
            bc = cache.setdefault(b, trig(b))
            lo, hi = np.searchsorted(z, [x - 2 * S, x + 2 * S + 1])
            bot, top = np.searchsorted(z, [y - 2 * S, y + 2 * S + 1])
            dx = z[lo:hi, None] - x
            dy = z[None, bot:top] - y
            c0, s0 = trig(a - b)
            h = S * (Q + max(0, abs(c0) - 2) + max(0, abs(s0) - 2)) // (2 * Q) - (D + 1) // 2
            static = maxproj(dx, dy, bc, 2) + R
            nom = maxproj(dx, dy, (c, s), 2) + R + ((abs(dx) + abs(dy) + 2) * D + S - 1) // S
            ok[lo:hi, bot:top] &= (static >= h) | (nom >= h)
        masks.append(ok)
    return (z, cs, masks, D, R)

def incidence(z, cs, masks, D, R, W, stride, group):
    # Points on a rational grid. For each cell×bearing, mark points guaranteed
    # strictly inside every square represented by that cell and angle interval.
    loc = z[::stride]
    gx, gy = np.meshgrid(loc, loc, indexing='ij')
    P = np.c_[gx.ravel(), gy.ravel()]
    tree = cKDTree(P)
    rr = []
    cc = []
    ids = []
    offset = 0
    H = S * S // (2 * (S + D)) - R - 1
    for k, (u, m) in enumerate(zip(cs, masks)):
        i, j = np.where(m & group)
        A = np.c_[z[i], z[j]]
        ids.extend(((k, int(ii), int(jj)) for ii, jj in zip(i, j)))
        if not len(A):
            continue
        # Any omission from this search only weakens the point cover. Threshold
        # is rechecked by integer guaranteed-containment before using each point.
        K = cKDTree(A).sparse_distance_matrix(tree, 800000, output_type='ndarray')
        ix, it = (K['i'], K['j'])
        d = P[it] - A[ix]
        yes = maxproj(d[:, 0], d[:, 1], u) < H
        rr.append(offset + ix[yes])
        cc.append(it[yes])
        offset += len(A)
    if not offset:
        return (None, None, None)
    rr = np.concatenate(rr)
    cc = np.concatenate(cc)
    cols = np.unique(cc)
    m = coo_matrix((np.ones(len(rr), np.int8), (rr, np.searchsorted(cols, cc))), shape=(offset, len(cols))).tocsr()
    return (m, P[cols], ids)

def certify(m, points, secs=20):
    n, k = m.shape
    v = np.ones(k)
    base = m @ v
    assert base.min() > 0
    best = (k / base.min(), v / base.min())
    start = time.perf_counter()
    seen = np.zeros(n, bool)
    rng = np.random.default_rng(772)
    sel = rng.choice(n, min(350, n), replace=False)
    seen[sel] = 1
    status = []
    for t in range(32):
        sel = np.flatnonzero(seen)
        sol = linprog(np.ones(k), A_ub=-m[sel].astype(float), b_ub=-np.ones(len(sel)), bounds=(0, None), method='highs', options={'time_limit': max(0.3, secs - (time.perf_counter() - start))})
        status.append([len(sel), int(sol.status)])
        if sol.x is None:
            break
        w = np.maximum(sol.x, 0.0)
        c = m @ w
        mn = float(c.min())
        if mn > 0.015 and w.sum() / mn < best[0]:
            best = (w.sum() / mn, w / mn)
        # Smoothing gives a certified proposal even in early separation iterations.
        for lam in [0.1, 0.3, 1.0]:
            v = w + lam * best[1]
            mmin = float((m @ v).min())
            cost = float(v.sum() / mmin)
            if cost < best[0]:
                best = (cost, v / mmin)
        viol = np.flatnonzero((c < 1 - 1e-08) & ~seen)
        if not len(viol) or time.perf_counter() - start >= secs:
            break
        bad = viol[np.argsort(c[viol], kind='stable')[:150]]
        sample = rng.choice(viol, size=min(600, len(viol)), replace=False)
        seen[np.r_[bad, sample]] = 1
    den = 10 ** 6
    wh = np.ceil(best[1] * den).astype(np.int64)
    cov = m @ wh
    floor_num = int(cov.min())
    assert floor_num > 0
    tot = int(wh.sum())
    weight = [[*map(int, pt), int(val)] for pt, val in zip(points, wh) if val]
    return {'rows': n, 'probe_count': k, 'nonzero': len(weight), 'weight_sum': tot, 'minimum_coverage': floor_num, 'upper': tot // floor_num, 'fractional_bound': tot / floor_num, 'weights': weight, 'iterations': status, 'seconds': time.perf_counter() - start}

def read(path):
    return [tuple((F(r[k]) for k in ['x', 'y', 'angle'])) for r in csv.DictReader(path.open())]

def run(f, L, W, M, stride, limit, split):
    z, cs, m, D, R = domain(f, L, W, M)
    groups = [np.ones((len(z), 1), bool)] if split is None else [z[:, None] < split, z[:, None] >= split]
    records = []
    for group in groups:
        A, P, ids = incidence(z, cs, m, D, R, W, stride, group)
        rec = certify(A, P, limit) if A is not None else {'upper': 0}
        records.append(rec)
        print(W, M, rec.get('rows'), rec.get('fractional_bound'), rec.get('seconds'), flush=True)
    return {'L_integer': L, 'W': W, 'M': M, 'delta_upper_integer': D, 'cell_radius_upper': R, 'stride': stride, 'split_center_cell_x': split, 'groups': records, 'upper': sum((q['upper'] for q in records))}
if __name__ == '__main__':
    f = read(Path(sys.argv[1]))
    w, m, st, limit = map(int, sys.argv[3:7])
    r = run(f, 8485536, w, m, st, limit, 4250000)
    Path(sys.argv[2]).write_text(json.dumps(r, separators=(',', ':')))
