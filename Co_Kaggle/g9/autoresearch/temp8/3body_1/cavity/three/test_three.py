"""Independent unpruned, all-faces MILP on tiny random fixtures; compare solver decisions."""
import itertools, warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from cavity import menus, free_sets
from triple import feasible, PAD

def reference(f, a, L):
    z = np.r_[a, f[:, 2]]
    p = 6
    rows = []
    rhs = []
    M = 8 * L + 10
    for i, j in [*itertools.combinations(range(3), 2), *((i, j + 3) for i in range(3) for j in range(len(f)))]:
        sel = []
        for b in [z[i], z[j]]:
            for k in range(4):
                phi = b + k * np.pi / 2
                u = np.array([np.cos(phi), np.sin(phi)])
                h = sum(((abs(np.cos(phi - t)) + abs(np.sin(phi - t))) / 2 for t in (z[i], z[j])))
                r = {2 * i: u[0], 2 * i + 1: u[1], p: -M}
                v = h * (1 + PAD) - M
                if j < 3:
                    r[2 * j] = -u[0]
                    r[2 * j + 1] = -u[1]
                else:
                    v += u @ f[j - 3, :2]
                rows.append(r)
                rhs.append(v)
                sel.append(p)
                p += 1
        rows.append(dict.fromkeys(sel, 1.0))
        rhs.append(1.0)
    A = np.zeros((len(rows), p))
    for i, r in enumerate(rows):
        for j, g in r.items():
            A[i, j] = g
    h = np.repeat((abs(np.cos(a)) + abs(np.sin(a))) / 2 + PAD, 2)
    bo = Bounds(np.r_[h, np.zeros(p - 6)], np.r_[L - h, np.ones(p - 6)])
    c = LinearConstraint(A, rhs, np.inf)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        sol = milp(c=np.zeros(p), integrality=np.r_[np.zeros(6), np.ones(p - 6)], bounds=bo, constraints=c, options={'time_limit': 5, 'threads': 1, 'mip_feasibility_tolerance': 1e-09})
    assert sol.status in [0, 2], sol.message
    return sol.status == 0

def run():
    rng = np.random.default_rng(349)
    win = 0
    for k in range(24):
        L = rng.uniform(1.95, 4.2)
        n = int(rng.integers(0, 4))
        f = np.c_[rng.uniform(0.5, L - 0.5, (n, 2)), rng.uniform(0, 1.5, n)]
        a = rng.uniform(0, 1.5, 3)
        q = free_sets(menus(f, a, L, pad=PAD), None)
        original = reference(f, a, L)
        status, p = feasible(f, a, q, seconds=4.0) if all(map(len, q)) else ({'status': 'no_free_center_numeric'}, None)
        assert status['status'] in {'highs_witness_pending_check', 'highs_infeasible_numeric', 'no_free_center_numeric', 'pair_support_rejected_numeric'}, status
        assert (p is not None) == original, (k, status, original)
        win += int(original)
    print(f'24 independent fixed-triple references agreed: {win} feasible and {24 - win} infeasible.')
if __name__ == '__main__':
    run()
