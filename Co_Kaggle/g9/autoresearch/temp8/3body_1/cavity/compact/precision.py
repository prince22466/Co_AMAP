"""Matched high-precision center refit to distinguish solver clearance from genuine gain."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from refit import separating_axes
from transfer import read, length
from choose import align
from cavity import half
from transfer_patch import serialize, verify

def polish(p, pad):
    p = align(p)
    n = len(p)
    L = length(p)
    R = 0.01
    h = half(p[:, 2, None])
    ht = np.repeat(h, 2).ravel()
    pos = p[:, :2].ravel()
    ij = cKDTree(p[:, :2]).query_pairs(2 ** 0.5 * (1 + 2 * R) + 1e-10, output_type='ndarray')
    i, j = ij.T
    U, H = separating_axes(p, i, j)
    k = len(i)
    gap = np.sum((p[i, :2] - p[j, :2]) * U, axis=1) - H
    rhs = np.r_[gap - pad, pos - ht - pad, L - pos - ht - pad]
    rr = np.r_[np.arange(k).repeat(4), np.arange(k, k + 2 * n), np.arange(k + 2 * n, k + 4 * n).repeat(2)]
    cc = np.r_[np.c_[2 * i, 2 * i + 1, 2 * j, 2 * j + 1].ravel(), np.arange(2 * n), np.c_[np.arange(2 * n), np.full(2 * n, 2 * n)].ravel()]
    dd = np.r_[np.c_[-U, U].ravel(), -np.ones(2 * n), np.tile([1, -1], 2 * n)]
    scale = 1024.0
    A = coo_matrix((dd * scale, (rr, cc)), shape=(len(rhs), 2 * n + 1)).tocsc()
    attempts = []
    for method, pre in [('highs', True), ('highs-ds', False), ('highs-ipm', False)]:
        r = linprog(np.r_[np.zeros(2 * n), 1], A_ub=A, b_ub=rhs * scale, bounds=[(-R, R)] * (2 * n) + [(-0.002, 0.002)], method=method, options={'presolve': pre, 'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
        attempts.append({'method': method, 'presolve': pre, 'message': r.message})
        if r.success:
            break
    if not r.success:
        return (None, attempts)
    q = p.copy()
    q[:, :2] += r.x[:-1].reshape(-1, 2)
    return (q, attempts)

def main(src, info, out):
    r = json.loads(info.read_text())
    n = r['n']
    inc = float(r['source_v20']['decimal']['side'])
    outcomes = []
    for tag, file in [('unchanged_S13', src), ('relocated', info.parent / r['rows'][-1]['output'])]:
        p = read(file, [n])[n]
        for pad in [1e-10, 1e-12]:
            q, attempts = polish(p, pad)
            if q is None:
                outcomes.append({'input': tag, 'clearance': pad, 'attempts': attempts, 'status': 'solver_unknown', 'win': False})
                continue
            bb = serialize(q)
            v = verify(bb, n)
            ok = all((x['reason'] == 'ok' for x in v.values()))
            d = {'input': tag, 'clearance': pad, 'attempts': attempts, 'status': 'verified' if ok else 'metric_rejected', 'v20': v, 'delta_side': float(v['decimal']['side']) - inc if ok else None, 'win': ok and all((float(t['side']) < inc - 1e-09 for t in v.values()))}
            outcomes.append(d)
            if d['win'] or (tag == 'relocated' and pad == 1e-12 and ok):
                name = f'offer_{tag}_{n}_{pad}.csv' if d['win'] else f'final_refit_{n}.csv'
                dest = out.parent / name
                dest.write_bytes(bb)
                assert verify(dest.read_bytes(), n) == v
                d['file'] = name
                d['sha256'] = hashlib.sha256(bb).hexdigest()
            print(tag, pad, ok, d['delta_side'])
    out.write_text(json.dumps(outcomes, indent=2))
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
