"""Independent checks of the fast pixel dilation, fixed coordinates, and saved coarse dual."""
import hashlib, json, math, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from certificate import trig, S, Q
from proof import read, domain, incidence
from area import dilate

def slow(m, cs, D, W):
    n = len(m)
    R = math.ceil(800000 / W) + 4
    out = np.zeros_like(m)
    a, b = cs
    for i, j in zip(*np.where(m)):
        for di in range(-R, R + 1):
            if not 0 <= i + di < n:
                continue
            for dj in range(-R, R + 1):
                if not 0 <= j + dj < n:
                    continue
                x = di * W
                y = dj * W
                lower = max(abs(x * a + y * b), abs(-x * b + y * a)) - 2 * (abs(x) + abs(y))
                rhs = Q * (S + D) + 2 * W * (abs(a) + abs(b) + 4)
                if 2 * lower <= rhs:
                    out[i + di, j + dj] = True
    return out

def main(src, known, coarse, area, out):
    f = read(src)
    p = read(known)
    assert p[:41] == f and len(p) == 60
    requested = F('8.48553530593275')
    enclosed = F('8.485536')
    edges = []
    # Any box of at most the proposed size enclosing the fixed exterior lies
    # inside [0,8.485536] on both axes. Axis-aligned edge squares suffice.
    for ax in [0, 1]:
        mins = min((v[ax] - F(1, 2) for v in f if v[2] == 0))
        maxs = max((v[ax] + F(1, 2) for v in f if v[2] == 0))
        assert maxs - requested >= 0 and mins + requested <= enclosed
        edges.append([str(mins), str(maxs)])
    rng = np.random.default_rng(576)
    tests = 0
    for W in [50000, 15000]:
        for k in [0, 1, 7, 17, 31]:
            raw = rng.random((28, 28)) < 0.035
            cs = trig(F(314159265359, 10 ** 11) * k / 90)
            a = dilate(raw, cs, 44000, W)
            b = slow(raw, cs, 44000, W)
            assert np.all(a >= b)
            tests += 1
    r = json.loads(coarse.read_text())
    z, cs, masks, D, R = domain(f, r['L_integer'], r['W'], r['M'])
    groups = [z[:, None] < r['split_center_cell_x'], z[:, None] >= r['split_center_cell_x']]
    bounds = []
    for mask, ww in zip(groups, r['groups']):
        A, P, ids = incidence(z, cs, masks, D, R, r['W'], r['stride'], mask)
        w = {tuple(a[:2]): a[2] for a in ww['weights']}
        v = np.array([w.get(tuple(x), 0) for x in P], np.int64)
        assert v.min() >= 0 and int(v.sum()) == ww['weight_sum'] and (int((A @ v).min()) == ww['minimum_coverage'])
        bounds.append(int(v.sum()) // int((A @ v).min()))
    ar = json.loads(area.read_text())
    t = ar['trials'][-1]
    assert len(ar['trials']) == 2 and t['surviving_known_centers'] == 19
    result = {'exterior_sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'known_partial_sha256': hashlib.sha256(known.read_bytes()).hexdigest(), 'axis_edge_ranges_as_fractions': edges, 'slow_dilation_checks': tests, 'coarse_probe_upper_per_group': bounds, 'initial_area_upper': ar['trials'][0]['upper'], 'refined_area_upper': t['upper'], 'known_lower': 19, 'required': 24, 'conclusion': 'inconclusive: 19 <= capacity <= 26; do not claim infeasible'}
    out.write_text(json.dumps(result, indent=2))
    print(result)
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]))
