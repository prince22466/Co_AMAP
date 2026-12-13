"""Blinded two-vacancy tests and a same-menu, fixed-contact LP comparator."""
import argparse, json, math, time
from pathlib import Path
from itertools import combinations_with_replacement
import numpy as np
from scipy.optimize import linprog
from cavity import half, normals, menus, joint, PAD
from refit import checks

def pinwheel(theta):
    # Four corner squares separated from a central square rotated by theta. The
    # necessary support of the center tile on a corner-to-corner separating axis
    # is 1/2 vs the corner's (cos+sin)/2; independently derive L from that axis.
    a = math.radians(theta)
    t = np.cos(a) + np.sin(a)
    L = 2 + 1 / t
    p = np.array([[x, y, 0.0] for x in [0.5, L - 0.5] for y in [0.5, L - 0.5]] + [[L / 2, L / 2, a]])
    # A rotated square only keeps quarter-turn symmetry, not mirror symmetry for
    # intermediate theta. Four actual center-to-corner displacements are C4 related.
    p[:, :2] = L / 2 + (p[:, :2] - L / 2) * (1 + 2e-05)
    return (p, L * (1 + 2e-05))

def mosaic(theta, k):
    one, L = pinwheel(theta)
    pieces = []
    for i in range(k):
        for j in range(k):
            pieces.append(one + [L * i + 0.0002, L * j + 0.0002, 0])
    return (np.concatenate(pieces), k * L + 0.0004)

def pairface(x, a, y, b):
    v = normals(a, b)
    t = np.arctan2(v[:, 1], v[:, 0])
    h = half(a - t) + half(b - t)
    gap = v @ (x - y) - h
    k = gap.argmax()
    return (v[k], h[k])

def fixed(frozen, L, angles, seed):
    """One fixed SAT face for every pair. No center trust bound; includes both label orders."""
    found = None
    calls = 0
    for i, a in enumerate(angles):
        for j, b in enumerate(angles):
            c = []
            d = []
            w = [half(a) + PAD, half(b) + PAD]
            bo = [(w[k], L - w[k]) for k in (0, 0, 1, 1)]
            for k, ang in enumerate([a, b]):
                for x, y, t in frozen:
                    v, h = pairface(seed[k], ang, [x, y], t)
                    row = np.zeros(4)
                    row[k * 2:k * 2 + 2] = -v
                    c.append(row)
                    d.append(-h - PAD - v @ [x, y])
            v, h = pairface(seed[0], a, seed[1], b)
            c.append(np.r_[-v, v])
            d.append(-h - PAD)
            r = linprog(np.zeros(4), A_ub=c, b_ub=d, bounds=bo, method='highs', options={'primal_feasibility_tolerance': 1e-09})
            calls += 1
            if r.x is not None and found is None:
                found = np.array([[*r.x[:2], a], [*r.x[2:], b]])
    return (found, calls)

def staged_seed(f, L):
    # Conventional cold start: place tiles greedily on the best 0.25 center lattice
    # at orientation zero, including repulsion from each previously inserted square.
    axis = np.linspace(0.5, L - 0.5, math.ceil((L - 1) / 0.25) + 1)
    pts = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    allp = f.copy()
    s = []
    for k in (0, 1):
        clearance = np.full(len(pts), np.inf)
        for x, y, t in allp:
            v = normals(0, t)
            u = np.arctan2(v[:, 1], v[:, 0])
            g = ((pts - [x, y]) @ v.T - half(u) - half(u - t)).max(axis=1)
            clearance = np.minimum(clearance, g)
        idx = int(clearance.argmax())
        q = pts[idx]
        s.append(q)
        allp = np.r_[allp, [[*q, 0]]]
    return np.array(s)

def valid(d):
    return d is not None and all((x['reason'] == 'ok' for x in d.values()))

def run():
    records = []
    # Construct and validate the truth separately; solver sees only frozen exterior and the angle menu.
    for theta, k, hide in [(45, 1, [3, 4]), (30, 1, [0, 4]), (15, 1, [1, 4]), (30, 2, [4, 6]), (15, 2, [9, 14]), (45, 2, [8, 9])]:
        p, L = mosaic(theta, k)
        known = checks(p)
        assert valid(known), (theta, k, known)
        frozen = np.delete(p, hide, axis=0)
        angles = np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
        seed = staged_seed(frozen, L)
        t = time.perf_counter()
        cloud = menus(frozen, angles, L)
        margin, pair, na = joint(cloud, angles)
        sec = time.perf_counter() - t
        certificate = checks(np.r_[frozen, pair]) if margin >= -1e-09 and pair is not None else None
        t = time.perf_counter()
        fp, nf = fixed(frozen, L, angles, seed)
        fsec = time.perf_counter() - t
        fc = checks(np.r_[frozen, fp]) if fp is not None else None
        controls = {'theta': theta, 'k': k, 'hidden': hide, 'box': L, 'truth': known, 'joint': certificate, 'joint_s': sec, 'joint_supported_pairs': na, 'fixed': fc, 'fixed_s': fsec, 'fixed_ordered_pairs': nf, 'fixed_seed': seed.tolist(), 'margin': None if not np.isfinite(margin) else margin, 'poses': None if pair is None else pair.tolist()}
        records.append(controls)
    return records
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows = run()
    args.out.write_text(json.dumps(rows, indent=2))
    print([(r['theta'], r['k'], valid(r['joint']), valid(r['fixed']), round(r['joint_s'], 2), round(r['fixed_s'], 2)) for r in rows])
