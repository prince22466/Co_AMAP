"""Independent LP-disjunction reference for selected two-mobile fixed-angle cases."""
import itertools, math, warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from cavity import menus, joint, half, PAD

def reference(frozen, angles, sizes, L):
    n = 2
    rows = []
    lo = []
    hi = []
    length = [s * half(a) + PAD for a, s in zip(angles, sizes)]
    bounds = [(length[k], L - length[k]) for k in [0, 0, 1, 1]]
    nb = 4
    if any((x > y for x, y in bounds)):
        return False
    pairs = [(0, 1)] + [(j, k + 2) for j in [0, 1] for k in range(len(frozen))]
    ang = np.r_[angles, frozen[:, 2]]
    sz = np.r_[sizes, np.ones(len(frozen))]
    bigM = 4 * L + 8
    for k, j in pairs:
        vv = []
        for z in [ang[k], ang[j]]:
            for i in range(4):
                phi = z + i * np.pi / 2
                v = np.array([np.cos(phi), np.sin(phi)])
                h = (sz[k] * half(ang[k] - phi) + sz[j] * half(ang[j] - phi)) * (1 + PAD)
                row = {2 * k: v[0], 2 * k + 1: v[1], nb: -bigM}
                rhs = h - bigM
                if j < 2:
                    row[2 * j] = -v[0]
                    row[2 * j + 1] = -v[1]
                else:
                    rhs += v @ frozen[j - 2, :2]
                rows.append(row)
                lo.append(rhs)
                hi.append(np.inf)
                vv.append(nb)
                nb += 1
        rows.append(dict.fromkeys(vv, 1.0))
        lo.append(1)
        hi.append(np.inf)
    arr = np.zeros((len(rows), nb))
    for i, r in enumerate(rows):
        for j, x in r.items():
            arr[i, j] = x
    b = np.array(bounds + [(0, 1)] * (nb - 4))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        sol = milp(c=np.zeros(nb), integrality=np.r_[np.zeros(4), np.ones(nb - 4)], bounds=Bounds(*b.T), constraints=LinearConstraint(arr, lo, hi), options={'threads': 1, 'time_limit': 5, 'mip_feasibility_tolerance': 1e-08})
    if sol.status not in [0, 2]:
        raise AssertionError(('inconclusive_reference', sol.message))
    return sol.status == 0

def test():
    rng = np.random.default_rng(4131)
    wins = 0
    cnt = 0
    diff = 0
    for i in range(28):
        L = rng.uniform(1.7, 3.8)
        n = int(rng.integers(0, 5))
        f = np.c_[rng.uniform(0.4, L - 0.4, (n, 2)), rng.uniform(0, 1.55, n)]
        ang = rng.uniform(0, 1.5, 2)
        sz = rng.uniform(0.7, 1.1, 2)
        cloud1 = menus(f, [ang[0]], L, size=sz[0])
        cloud2 = menus(f, [ang[1]], L, size=sz[1])
        # Single ordered pair, using distinct clouds and bearings.
        from cavity import normals, free_sets
        U = normals(*ang)
        t = np.arctan2(U[:, 1], U[:, 0])
        M = (sz[0] * half(t - ang[0]) + sz[1] * half(t - ang[1])) * (1 + PAD)
        for d in [None] + ([0] if n else []):
            v = free_sets(cloud1, d)[0]
            w = free_sets(cloud2, d)[0]
            yes = bool(len(v) and len(w) and ((np.max(v @ U.T, axis=0) - np.min(w @ U.T, axis=0) - M).max() >= 0))
            ff = f if d is None else np.delete(f, d, axis=0)
            gold = reference(ff, ang, sz, L)
            assert yes == gold, (i, d, yes, gold)
            wins += yes
            cnt += 1
            if d is not None:
                for c, p, s, alpha in [(cloud1, v, sz[0], ang[0]), (cloud2, w, sz[1], ang[1])]:
                    actual = free_sets(menus(ff, [alpha], L, size=s), None)[0]
                    D = np.c_[np.cos(np.arange(20)), np.sin(np.arange(20))]
                    assert bool(len(actual)) == bool(len(p))
                    if len(p):
                        assert np.max(np.abs((actual @ D.T).max(axis=0) - (p @ D.T).max(axis=0))) < 2e-08
                diff += 1
    print(f'{cnt} reference MILP agreements: {wins} feasible, {cnt - wins} infeasible; {diff} deletion-cache checks')
if __name__ == '__main__':
    test()
