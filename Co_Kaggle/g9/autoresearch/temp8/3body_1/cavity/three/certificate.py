"""Integer proof checker for impossibility of three disk centers with fixed square obstacles.

Reads decimal geometry as exact rationals. A positive 'no_triangle' is a proof
for exactly these stationary obstacles, relative positions and square box.
The algorithm does not use a floating-point trigonometric or distance function.
"""
import csv, hashlib, itertools, json, math, sys
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np
S = 1000000
Q = 10000000

@lru_cache(maxsize=2048)
def trig(a):
    """Integer sine/cosine approximations; each coordinate errs by strictly <2/Q."""
    assert abs(a) <= 8
    degree = 20
    while abs(a) ** (degree + 1) * 2 * Q >= math.factorial(degree + 1):
        degree += 1
    # The next-order Lagrange remainder of sin or cos is bounded by the above
    # power over factorial, because all real derivatives have magnitude <=1.
    t = F(1)
    c = F(0)
    s = F(0)
    for k in range(degree + 1):
        if k % 4 == 0:
            c += t
        elif k % 4 == 1:
            s += t
        elif k % 4 == 2:
            c -= t
        else:
            s -= t
        t *= a / F(k + 1)
    return (math.floor(c * Q), math.floor(s * Q))

def check(obstacles, L, W):
    # Conservative range guards prove every integer ndarray operation below
    # stays within signed int64, including the squared-distance comparisons.
    assert F(1) <= L <= 64 and 0 < W <= 100000 and (W % 2 == 0)
    n = math.ceil((L - 1) * S / W)
    assert 0 < n <= 4000
    z = np.arange(n, dtype=np.int64) * W + S // 2 + W // 2
    alive = np.ones((n, n), dtype=bool)
    # sqrt(1/2)<708/1000; W*708/1000 upper-bounds cell circumradius.
    R = (708 * W + 999) // 1000
    inner = S // 2 - R
    for xs, ys, angs in obstacles:
        x, y, a = (F(xs), F(ys), F(angs))
        assert abs(x) <= 65 and abs(y) <= 65
        xc = math.floor(S * x)
        yc = math.floor(S * y)
        co, si = trig(a)
        # Only tells us where to look for blocking certificates; skipping a
        # truly colliding cell can make the test weaker but can never prove a false exclusion.
        il, ir = np.searchsorted(z, [xc - 2 * S, xc + 2 * S + 1])
        jl, jr = np.searchsorted(z, [yc - 2 * S, yc + 2 * S + 1])
        dx = z[il:ir, None] - xc
        dy = z[None, jl:jr] - yc
        # Rotating the integer center-difference into obstacle coordinates:
        # position rounding contributes at most 2 grid units; coefficient
        # rounding contributes at most 2(|dx|+|dy|)/Q grid units.
        error_num = 2 * (abs(dx) + abs(dy)) + Q - 1
        ux = (abs(dx * co + dy * si) + error_num) // Q + 2
        uy = (abs(-dx * si + dy * co) + error_num) // Q + 2
        u = np.maximum(0, ux - S // 2)
        v = np.maximum(0, uy - S // 2)
        # Distance from cell center to the obstacle is at most hypot(u,v)/S.
        # Distance to a set is 1-Lipschitz. Strict < means all points in this
        # cell put the inscribed 1/2-radius disk in the obstacle interior.
        alive[il:ir, jl:jr] &= u * u + v * v >= inner * inner
    ix, iy = np.where(alive)
    pts = np.stack([z[ix], z[iy]], axis=1)
    m = len(pts)
    if m > 4000:
        return {'status': 'resource_cap_unknown', 'W': W, 'cells': m}
    # max |x1-x2| <= |cell center delta|+W, and likewise for y. If two
    # true centers could be >=S apart, this upper bound must be >=S².
    dxy = abs(pts[:, None, :] - pts[None, :, :]) + W
    edges = (dxy * dxy).sum(axis=2) >= S * S
    np.fill_diagonal(edges, False)
    # Each cell diameter <S, so distinct legal disk centers require distinct vertices.
    ij = np.column_stack(np.where(np.triu(edges, 1)))
    tri = None
    for i, j in ij:
        third = np.flatnonzero(edges[i] & edges[j])
        if len(third):
            tri = [int(i), int(j), int(third[0])]
            break
    return {'status': 'triangle_unresolved' if tri else 'no_triangle_proved', 'W': W, 'cells': m, 'edges': len(ij), 'remaining_cells_sha256': hashlib.sha256(pts.astype('<i8').tobytes()).hexdigest()}

def main(csvpath, results, out):
    raw = csvpath.read_bytes()
    data = list(csv.DictReader(raw.decode().splitlines()))
    assert all(int(r['n'])==len(data) and int(r['square_id'])==i and int(r['id'])==len(data)*(len(data)-1)//2+i for i,r in enumerate(data))
    obs = [tuple((r[k] for k in ('x', 'y', 'angle'))) for r in data]
    results = json.loads(results.read_text(), parse_float=F)
    L = F(results['ranking_winner']['L'])
    cert = []
    for row in results['trials']:
        deleted = set(row['deleted'])
        assert len(deleted)==2 and all(0<=i<len(obs) for i in deleted)
        f = [v for i, v in enumerate(obs) if i not in deleted]
        bounds = []
        for w in [80000, 40000, 20000]:
            v = check(f, L, w)
            bounds.append(v)
            if v['status'] != 'triangle_unresolved':
                break
        cert.append({'deleted': row['deleted'], 'bounds': bounds})
        print(row['deleted'], bounds[-1]['status'], bounds[-1]['W'], bounds[-1]['cells'])
    # Independent positive control on the exact same bytes: all three original
    # donor squares really fit when removed. The outer bound must not exclude them.
    hid = results['matched_recovery']['hidden']
    f = [v for i, v in enumerate(obs) if i not in set(hid)]
    positive = check(f, L, 40000)
    assert positive['status'] == 'triangle_unresolved'
    rec = {'normalized_donor_sha256': hashlib.sha256(raw).hexdigest(), 'box_rational': str(L), 'units_per_length': S, 'trig_denominator': Q, 'certificates': cert, 'known_three_fit_positive_control': {'hidden': hid, 'bound': positive}}
    out.write_text(json.dumps(rec, indent=2))
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
