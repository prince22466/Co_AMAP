"""Board 4925a9ca: n403-only source, hard parents, independent checks."""
from pathlib import Path
import csv
import hashlib
import io
import math

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from autoresearch.common.metric_v20 import evaluate_single_puzzle

S = 20.564935730272258
BOUND = 21.5649365
GUARD = 1 + 3e-8
GAP = 1e-8
PARENT_SHA = 'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
SHA = '387588dab8f326c410fbc1904707633548bdf741e9560f5d8d7110d08ce40dd2'


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def folded(a):
    return abs((a + np.pi/4) % (np.pi/2) - np.pi/4)


def gaps(a, b, i, j):
    dx, dy, da = (a[i] - b[j]).T
    t, u = a[i, 2], b[j, 2]
    cc, ss = np.cos(t), np.sin(t)
    C, T = np.cos(u), np.sin(u)
    best = np.maximum.reduce((abs(dx*cc + dy*ss), abs(dy*cc - dx*ss),
                              abs(dx*C + dy*T), abs(dy*C - dx*T)))
    return best - .5*(1 + abs(np.cos(da)) + abs(np.sin(da)))


def spans(z):
    h = .5*(abs(np.cos(z[:, 2])) + abs(np.sin(z[:, 2])))[:, None]
    return (z[:, :2] - h).min(0), (z[:, :2] + h).max(0)


def hard(z, bound, centered=True):
    i, j = np.triu_indices(len(z), 1)
    lo, hi = spans(z)
    side = max(hi - lo)
    margin = gaps(z, z, i, j).min()
    ensure(margin >= GAP and side <= bound, 'pair or width')
    if centered:
        ensure(max(abs(lo).max(), abs(hi).max()) <= bound/2, 'wall')
    return dict(n=len(z), pairs=len(i), side=float(side), min_gap=float(margin))


def source(filename):
    path = Path(filename)
    ensure(hashlib.sha256(path.read_bytes()).hexdigest() == PARENT_SHA, 'S13')
    with path.open('rb') as f:
        lines = [next(f)]
        for row in f:
            if row.split(b',', 2)[1] == b'403':
                lines.append(row)
                if len(lines) == 404:
                    break
    raw = b''.join(lines)
    ensure(hashlib.sha256(raw).hexdigest() == SHA, 'source hash')
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    n, _, width, message = evaluate_single_puzzle(403, rows)
    ensure(n == 403 and message == 'ok' and abs(float(width) - S) < 1e-12, message)
    a = data(rows)
    lo, hi = spans(a)
    a[:, :2] -= (lo + hi) / 2
    i, j = np.triu_indices(n, 1)
    c = gaps(a, a, i, j) <= 1e-7
    f = folded(a[:, 2])
    steep = f > math.radians(1)
    flat = f <= math.radians(1e-4)
    links = c & steep[i] & steep[j] & (folded(a[i, 2] - a[j, 2]) < 1e-5)
    matrix = coo_matrix((np.ones(links.sum()), (i[links], j[links])), shape=(n,n))
    _, labels = connected_components(matrix, directed=False)
    core = np.bincount(labels)[labels] == 71
    flatlinks = c & ((core[i] & flat[j]) | (core[j] & flat[i]))
    end = np.zeros(n, bool)
    end[np.where(core[i][flatlinks], i[flatlinks], j[flatlinks])] = True
    ensure(core.sum() == 71 and flatlinks.sum() == 40 and steep.sum() == 75,
           'source component')
    info = dict(source=SHA, literal=width, core=int(core.sum()), flat_contacts=int(flatlinks.sum()),
                core_endpoints=int(end.sum()))
    return a, np.r_[core, np.zeros(41, bool)], np.r_[end, np.zeros(41, bool)], info


def transform(z, rx=False, ry=False, turns=0):
    q = z.copy()
    if rx:
        q[:,0] *= -1
    if ry:
        q[:,1] *= -1
    if rx != ry:
        q[:,2] *= -1
    for _ in range(turns):
        q[:, :2] = q[:, (1,0)] * [-1, 1]
    # Unit squares are invariant under a quarter turn.
    return q


def harden(z):
    q = z.copy()
    q[:, :2] *= GUARD
    return q


def parents(a):
    d = S-20
    frame = [[S+.5, d/2+j+.5, 0] for j in range(20)]
    frame += [[d/2+i+.5, S+.5, 0] for i in range(21)]
    for mount in range(4):
        for orientation in range(8):
            b = transform(a, rx=(orientation>=4), turns=orientation%4)
            b[:, :2] += S/2
            q = np.vstack((b, frame))
            q[:, :2] -= (S+1)/2
            yield harden(transform(q, rx=bool(mount&1), ry=bool(mount&2)))


def control():
    rows = []
    for x in (-1.5, 1.5):
        for y in (-1.5, 1.5):
            angle = math.pi/12 if x*y>0 else 0
            c, s = math.cos(angle), math.sin(angle)
            for i in (-.5, .5):
                for j in (-.5, .5):
                    rows.append((x+c*i-s*j, y+s*i+c*j, angle))
    a = harden(np.array(rows))
    return a, transform(a, turns=1)


def data(rows):
    return np.array([[float(r[k]) for k in ('x', 'y', 'angle')] for r in rows])


def independent(z):
    """Project actual vertices, independently of the center-gap expression."""
    c, s = np.cos(z[:, 2]), np.sin(z[:, 2])
    basis = np.stack((np.c_[c, s], np.c_[-s, c]), axis=1)
    corners = z[:, None, :2] + (np.array([[1,1],[1,-1],[-1,-1],[-1,1]])*.5) @ basis
    i, j = np.triu_indices(len(z), 1)
    per_pair = np.full(len(i), -np.inf)
    for k in (i, j):
        for row in (0,1):
            t = basis[k, row]
            p = np.einsum('ijk,ik->ij', corners[i], t)
            q = np.einsum('ijk,ik->ij', corners[j], t)
            per_pair = np.maximum(per_pair, np.maximum(p.min(1)-q.max(1), q.min(1)-p.max(1)))
    ensure(per_pair.min() >= GAP, 'corner projection')
    return float(per_pair.min())


def certify(z, bound):
    info = hard(z, bound)
    raw = 'square_id,x,y,angle\n' + ''.join(
        f'{k},{x:.17g},{y:.17g},{theta:.17g}\n' for k,(x,y,theta) in enumerate(z))
    info['sha'] = hashlib.sha256(raw.encode()).hexdigest()
    for key in ('literal','round_trip','default'):
        buf = raw if key=='literal' else pd.read_csv(io.StringIO(raw),
            float_precision='round_trip' if key=='round_trip' else None).to_csv(index=False)
        rows = list(csv.DictReader(io.StringIO(buf)))
        num, _, w, why = evaluate_single_puzzle(len(rows), rows)
        ensure(why=='ok' and num==len(z) and float(w)<=bound, (key,why,w))
        info[key] = dict(width=w, corner_gap=independent(data(rows)))
    return info
