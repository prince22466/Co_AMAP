"""A second-order cone corrector, followed by matched true separating-axis center refits."""
import json, sys, hashlib, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from spine import analyze, linear, block
from choose import align
from refit import refit
from pilot import center
from transfer import read, length
from transfer_patch import serialize, verify, group
from precision import polish

def accel(p, m, v):
    n = len(p)
    g, J, t = linear(p, length(p), m)
    nd, nr, up = t
    i, j, k, b = m[0].T
    pair = j >= 0
    va = v[:, 2]
    ak = np.where(pair, va[k], 0.0)
    dv = v[i, :2] - np.where(pair[:, None], v[j, :2], 0.0)
    fpp = -nd * ak ** 2 + 2 * ak * np.sum(up * dv, axis=1) + nr * (va[b] - ak) ** 2
    act = g < 1e-06
    first = J @ v.ravel()
    stat = act & (first < 2e-06)
    if np.min(first[act]) < -3e-06:
        return None
    K = 3 * n
    A = -np.c_[J[stat], m[3][stat]]
    rhs = fpp[stat]
    limit = 16.0
    lp = linprog(np.r_[np.zeros(K), 1.0], A_ub=A, b_ub=rhs, bounds=[(-limit, limit)] * K + [(-50, 50)], method='highs')
    assert lp.success, lp.message
    A2 = np.r_[np.c_[A, np.zeros(len(rhs))], np.c_[np.eye(K), np.zeros(K), -np.ones(K)], np.c_[-np.eye(K), np.zeros(K), -np.ones(K)]]
    s = linprog(np.r_[np.zeros(K + 1), 1.0], A_ub=A2, b_ub=np.r_[rhs, np.zeros(2 * K)], bounds=[(-limit, limit)] * K + [(-50, lp.fun + 5e-08), (0, limit)], method='highs')
    assert s.success, s.message
    return ({'ddL': float(lp.fun), 'min_initial_slope': float(first[act].min()), 'opening_first_order': int((act & ~stat).sum()), 'accel_max': float(s.x[-1])}, s.x[:-2].reshape(-1, 3))

def legal(seed, L):
    # The refit reselects every separating face from the actual finite seed and
    # releases ALL centers; candidate bearings are unchanged for independent validation.
    cap = L + 0.55
    res = refit(center(seed, cap), cap, 0.4, clearance=1.5e-07)
    if res is None:
        return (None, None)
    q = res[1]
    bb = serialize(q)
    v = verify(bb, len(q))
    if not all((t['reason'] == 'ok' for t in v.values())):
        return (None, None)
    return (max((float(t['side']) for t in v.values())), q)

def run(p, name, out):
    L = length(p)
    m, D, stats = analyze(p)
    raw = []
    trials = []
    for key, v in [('origin', np.zeros_like(p)), *D]:
        for s in [1] if key in ['one_sided', 'origin', 'cone_random'] else [-1, 1]:
            v0 = s * v
            ac = accel(p, m, v0)
            if ac is None:
                continue
            vrec, z = ac
            raw.append((key, v0, z, vrec))
    # Budget-match non-control direction sets by class: at most six rays in each.
    used = {}
    witness = None
    best = float('inf')
    seen = {}
    family_best = {}
    t0 = time.perf_counter()
    for k, (key, v, z, ac) in enumerate(raw):
        if used.get(key, 0) >= 6:
            continue
        used[key] = used.get(key, 0) + 1
        for t in [0.0] if key == 'origin' else [0.035, 0.1, 0.225]:
            trial = p + t * v + 0.5 * t * t * z
            candidate, q = legal(trial, L)
            r = {'mode': key, 'ray': k, 'amplitude': t, 'delta_side': None if candidate is None else candidate - L, 'v20_best_side': candidate, 'seed_max_relative_angular_shift': float(abs(trial[:, 2] - p[:, 2]).max()), **ac}
            trials.append(r)
            if candidate is not None and (key not in family_best or candidate < family_best[key][0]):
                family_best[key] = (candidate, q)
            if candidate is not None and candidate < best:
                best = candidate
                witness = (q, key, k, t)
    assert witness is not None
    bestp, key, k, t = witness
    prec = []
    for label, q in [('original', p), ('best_measured', bestp)]:
        v, steps = polish(q, 1e-10)
        if v is not None:
            bb = serialize(v)
            metric = verify(bb, len(v))
            valid = all((t['reason'] == 'ok' for t in metric.values()))
            r = {'arm': label, 'checks': metric, 'candidate': bool(valid and max((float(t['side']) for t in metric.values())) < L - 1e-09)}
            if valid:
                fn = f'{name}_{label}.csv'
                (out / fn).write_bytes(bb)
                r['file'] = fn
                r['sha256'] = hashlib.sha256(bb).hexdigest()
            prec.append(r)
        else:
            prec.append({'arm': label, 'status': 'LP_unknown', 'attempts': steps})
    br = {}
    for tag, (val, pose) in family_best.items():
        bb = serialize(pose)
        vv = verify(bb, len(p))
        assert all((t['reason'] == 'ok' for t in vv.values()))
        br[tag] = {'verified_routes': vv, 'sha256': hashlib.sha256(bb).hexdigest()}
    return {'start_side': L, 'best_per_family': br, 'spectrum': stats, 'tested_counts': used, 'trials': trials, 'best_mode': key, 'best_amplitude': t, 'best_side': best, 'polish': prec, 'seconds': time.perf_counter() - t0}

def main(src, out):
    out.mkdir(exist_ok=True, parents=True)
    q = block(3, np.pi / 4)
    L = length(q)
    q = np.r_[q, [[0.534, 0.534, 0.0], [L - 0.534, L - 0.534, 0.0]]]
    q = align(q)
    v = verify(serialize(q), len(q))
    assert all((t['reason'] == 'ok' for t in v.values()))
    c = run(q, 'control', out)
    (out / 'control.json').write_text(json.dumps({'source': v, **c}, indent=2))
    print('control', c['spectrum'], c['best_side'], c['best_mode'], flush=True)
    p = align(read(src, [37])[37])
    r = run(p, 'n37', out)
    sv = verify(group(src, 37), 37)
    (out / 'real.json').write_text(json.dumps({'source': sv, **r}, indent=2))
    print('real', r['spectrum'], r['best_side'], r['best_mode'], flush=True)
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]))
