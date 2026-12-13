"""Choose a single connected patch by the idealized effect of removing its tiles."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import shortest_path
from refit import separating_axes
from transfer import read, length
from cavity import half
PAD = 1e-08

def align(p):
    p = p.copy()
    h = half(p[:, 2, None])
    p[:, :2] -= (p[:, :2] - h).min(axis=0)
    return p

def fixed_lp(p, R=0.075, report=False):
    n = len(p)
    h = half(p[:, 2, None])
    L0 = length(p)
    ht = np.repeat(h, 2).ravel()
    indices = cKDTree(p[:, :2]).query_pairs(2 ** 0.5 * (1 + 2 * R) + 0.0001, output_type='ndarray')
    i, j = indices.T
    u, H = separating_axes(p, i, j)
    k = len(i)
    pos = p[:, :2].ravel()
    lo = np.maximum(ht + PAD, pos - R)
    hi = pos + R
    rr = np.r_[np.arange(k).repeat(4), np.arange(k, k + 2 * n).repeat(2)]
    cc = np.r_[np.c_[2 * i, 2 * i + 1, 2 * j, 2 * j + 1].ravel(), np.c_[np.arange(2 * n), np.full(2 * n, 2 * n)].ravel()]
    vv = np.r_[np.c_[-u, u].ravel(), np.tile([1, -1], 2 * n)]
    A = coo_matrix((vv, (rr, cc)), shape=(k + 2 * n, 2 * n + 1)).tocsc()
    rhs = np.r_[-H - PAD, -ht - PAD]
    r = linprog(np.r_[np.zeros(2 * n), 1], A_ub=A, b_ub=rhs, bounds=[*zip(lo, hi), (0, L0 + 1)], method='highs', options={'primal_feasibility_tolerance': 1e-09})
    assert r.success, r.message
    if not report:
        return float(r.x[-1])
    press = -r.ineqlin.marginals[:k]
    stress = np.bincount(np.r_[i, j], weights=np.tile(press, 2), minlength=n)
    return (float(r.x[-1]), stress)

def patches(p, stress):
    n = len(p)
    tree = cKDTree(p[:, :2])
    D = tree.sparse_distance_matrix(tree, 1.52, output_type='coo_matrix')
    d = shortest_path(D, directed=False)
    seeds = []
    out = []
    for i in np.argsort(-stress, kind='stable'):
        if stress[i] < 1e-07:
            continue
        if all((np.linalg.norm(p[i, :2] - p[j, :2]) > 2.65 for j in seeds)):
            seeds.append(int(i))
        if len(seeds) >= 8:
            break
    for s in seeds:
        for k in (8, 14, 22):
            v = np.argsort(d[s], kind='stable')[:k]
            assert np.isfinite(d[s, v]).all()
            out.append((s, v))
    return out

def main(src, out):
    data = read(src, [232, 342, 371, 421])
    result = []
    for n, p in data.items():
        p = align(p)
        inc = length(p)
        base, pressure = fixed_lp(p, report=True)
        a = []
        for s, where in patches(p, pressure):
            rem = np.delete(p, where, axis=0)
            bound = fixed_lp(rem)
            a.append({'seed': s, 'tiles': where.tolist(), 'released_side': bound, 'room': inc - bound})
        result.append({'n': n, 'old': inc, 'fixed_LP': base, 'trials': a})
        print(n, max(((r['room'], len(r['tiles'])) for r in a)), flush=True)
    # Compare shrink per released tile, cap large trivially loose releases at 0.02.
    candidates = [(min(0.02, r['room']) / len(r['tiles']), r['room'], a['n'], r) for a in result for r in a['trials']]
    _, _, n, p = max(candidates, key=lambda x: (x[0], x[1]))
    out.write_text(json.dumps({'selected_n': n, 'selected_patch': p, 'selection': 'maximum min(0.02, released-side room) per tile; raw room as tie-breaker', 'counts': result}, indent=2))
    print('winner', n, p)
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]))
