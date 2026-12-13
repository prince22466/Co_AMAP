"""Rank strict donor targets by a feasible fractional entrant, not by submission poses."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cavity import half
from transfer import read, length, rearrange

def screen(f, L, step=0.16):
    z = np.linspace(0.25, L - 0.25, round((L - 0.5) / step) + 1)
    pts = np.stack(np.meshgrid(z, z), axis=-1).reshape(-1, 2)
    t = cKDTree(pts).sparse_distance_matrix(cKDTree(f[:, :2]), np.sqrt(2) + 1e-06, output_type='ndarray')
    i, j = (t['i'], t['j'])
    d = pts[i] - f[j, :2]
    b = f[j, 2]
    cb, sb = (np.cos(b), np.sin(b))
    pb = np.maximum(abs(d[:, 0] * cb + d[:, 1] * sb), abs(-d[:, 0] * sb + d[:, 1] * cb))
    wall = np.minimum(pts, L - pts).min(axis=1)
    best = (0.0, None, None)
    for a in np.deg2rad(np.arange(0, 90, 10)):
        ca, sa = (np.cos(a), np.sin(a))
        pa = np.maximum(abs(d[:, 0] * ca + d[:, 1] * sa), abs(-d[:, 0] * sa + d[:, 1] * ca))
        r = half(a - b)
        size = np.maximum(2 * (pa - r), (pb - 0.5) / r)
        allowed = np.minimum(1.0, wall / half(a))
        np.minimum.at(allowed, i, size)
        k = int(np.argmax(allowed))
        best = max(best, (float(allowed[k]), pts[k].tolist(), float(a)), key=lambda x: x[0])
    return {'size': best[0], 'center': best[1], 'angle': best[2]}

def run(csv, out):
    ids = [155, 242, 309, 367, 456, 491, 738, 794]
    D = read(csv, {k for n in ids for k in (n - 1, n)})
    rows = []
    for n in ids:
        if n - 1 not in D:
            continue
        inc = length(D[n]) if n in D else np.ceil(np.sqrt(n))
        L = float(inc) - 0.0001
        if length(D[n - 1]) >= L - 5e-07:
            continue
        q = rearrange(D[n - 1], L, [0.5, 0.5])
        r = screen(q, L)
        r.update(n=n, L=L, donor_side=float(length(D[n - 1])))
        rows.append(r)
    rows.sort(key=lambda r: r['size'], reverse=True)
    out.write_text(json.dumps(rows, indent=2))
    print([(r['n'], round(r['size'], 5)) for r in rows])
if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
