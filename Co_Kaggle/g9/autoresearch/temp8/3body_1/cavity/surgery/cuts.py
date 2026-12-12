"""Select complementary, disjoint phase-change patches and certify surviving stress where possible."""
import itertools, json, sys, math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from transfer import read, length
from choose import align
U = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]], int)

def geometry(p):
    n = len(p)
    diamond = abs(np.sin(2 * p[:, 2])) > 0.5
    uabs = abs(U)
    H = np.where(diamond[:, None], np.max(uabs, axis=1)[None, :] / np.sqrt(2), (uabs.sum(axis=1) / 2)[None, :])
    I = []
    C = []
    V = []
    tags = []
    bb = []
    terms = []

    def add(idx, coef, f, t, s):
        I.extend([len(bb)] * len(idx))
        C.extend(idx)
        V.extend(coef)
        tags.append(f)
        bb.append(t)
        terms.append(s)
    for i, j in cKDTree(p[:, :2]).query_pairs(1.415, output_type='ndarray'):
        margin = ((p[i, :2] - p[j, :2]) @ U.T - H[i] - H[j]) / np.linalg.norm(U, axis=1)
        k = int(margin.argmax())
        # Only the touching original constraints are retained. The bound grants
        # all other pairs arbitrary freedom; missing a contact weakens the certificate.
        if abs(margin[k]) > 2e-07:
            continue
        u = U[k]
        s = sum((int(uabs[k].sum()) if not diamond[t] else 0 for t in (i, j)))
        h = int(diamond[i]) + int(diamond[j])
        add([2 * i, 2 * i + 1, 2 * j, 2 * j + 1], [*u, *-u], (int(i), int(j)), H[i, k] + H[j, k], (s, h, 2))
    for i in range(n):
        for c in range(2):
            v = H[i, 0]
            s = (0, 1, 1) if diamond[i] else (1, 0, 1)
            add([2 * i + c], [1], (int(i),), v, s)
            add([2 * i + c, 2 * n], [-1, 1], (int(i),), v, s)
    M = coo_matrix((V, (I, C)), shape=(len(bb), 2 * n + 1)).tocsr()
    return (M, np.array(bb), tags, terms, diamond)

def bound(model, deleted, certificate=False):
    M, bb, tags, terms, diamond = model
    dr = set(deleted)
    use = np.array([k for k, t in enumerate(tags) if not dr.intersection(t)], int)
    A = M[use]
    out = linprog(np.r_[np.zeros(M.shape[1] - 1), 1.0], A_ub=-A, b_ub=-bb[use], bounds=[(None, None)] * M.shape[1], method='highs')
    assert out.success, out.message
    res = {'lp_lower': float(out.fun)}
    if certificate:
        y = -out.ineqlin.marginals
        non = np.flatnonzero(y > 1e-08)
        mult = [F(float(y[k])).limit_denominator(4096) for k in non]
        vec = [F(0)] * M.shape[1]
        bnd = F(0)
        w = []
        # Lower bound for each actual half-support at these integer directions:
        # angular error <=1e-9 relative to exact 0 or pi/4, support Lipschitz <=1.
        # 0.70710678118^2 < 1/2 exactly, hence that rational is below 1/sqrt(2).
        hmin = F(70710678118, 10 ** 11)
        assert 2 * hmin * hmin < 1
        for k, m in zip(use[non], mult):
            assert m >= 0
            row = M[k]
            for i, v in zip(row.indices, row.data):
                vec[i] += m * int(v)
            s, h, num = terms[k]
            bnd += m * (F(s, 2) + h * hmin - F(num, 10 ** 9))
            w.append([int(k), str(m)])
        assert vec == [F(0)] * (len(vec) - 1) + [F(1)]
        res.update(dual_components=w, certified_lower=str(bnd), conservative_side=float(bnd))
    return res

def choices(p, model, size=6):
    dia = model[-1]
    dist = np.linalg.norm(p[:, None, :2] - p[None, :, :2], axis=2)
    touch = [(i, j) for t in model[2] if len(t) == 2 for i, j in [t] if dia[i] != dia[j]]
    ia = sorted({i if not dia[i] else j for i, j in touch})
    ib = sorted({i if dia[i] else j for i, j in touch})
    mid = length(p) / 2
    # Fold out equivalent choices for A by taking just one staircase (NW).
    ia = [i for i in ia if p[i, 0] < mid and p[i, 1] > mid]
    setsA = {i: np.argsort(dist[i], kind='stable')[:size].tolist() for i in ia}
    setsB = {j: np.argsort(dist[j], kind='stable')[:size].tolist() for j in ib}
    out = []
    single = {}
    for i, j in itertools.product(ia, ib):
        A = setsA[i]
        B = setsB[j]
        if min(dist[np.ix_(A, B)].ravel()) < 1.6:
            continue
        for k, v in [(i, A), (j, B)]:
            if k not in single:
                single[k] = bound(model, v)['lp_lower']
        union = bound(model, A + B)['lp_lower']
        out.append({'axis_to_diamond': i, 'diamond_to_axis': j, 'A': A, 'B': B, 'A_lower': single[i], 'B_lower': single[j], 'both_lower': union, 'synergy': min(single[i], single[j]) - union, 'patch_distance': float(min(dist[np.ix_(A, B)].ravel()))})
    out.sort(key=lambda r: (round(r['synergy'], 8), -round(r['both_lower'], 8), r['patch_distance']), reverse=True)
    return out

def main(src, out):
    p = align(read(src, [65])[65])
    m = geometry(p)
    raw = np.rad2deg(p[:, 2])
    assert np.max(np.minimum(abs(raw), abs(raw - 45))) < 1e-08
    cases = choices(p, m)
    c = cases[0]
    r = {'s13_side': float(length(p)), 'pairs_considered': len(cases), 'selected': c, 'all_pair_screen': cases, 'contact_count': sum((len(z) == 2 for z in m[2])), 'relaxations': {k: bound(m, v, True) for k, v in [('none', []), ('A', c['A']), ('B', c['B']), ('both', c['A'] + c['B'])]}}
    wide = []
    for size in [9, 12, 15, 18, 21]:
        group = choices(p, m, size)
        if group:
            wide.append({'size': size, 'screened': len(group), 'selected': group[0]})
    r['larger_patches'] = wide
    r['all_small_duals'] = [bound(m, w['A'] + w['B'], True) for w in cases]
    big = next((w['selected'] for w in wide if w['selected']['synergy'] > 0.02))
    r['wide_duals'] = {k: bound(m, v, True) for k, v in [('A', big['A']), ('B', big['B']), ('both', big['A'] + big['B'])]}
    out.write_text(json.dumps(r, indent=2))
    print(c, {k: v['conservative_side'] for k, v in r['relaxations'].items()})
    print([(w['size'], w['screened'], w['selected']['both_lower'], w['selected']['synergy']) for w in wide])
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]))
