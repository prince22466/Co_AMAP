"""Integer footprint-area cover of arbitrary unit-square placements."""
import numpy as np
import math, json, sys, time
from fractions import Fraction as F
from pathlib import Path
from proof import domain, read, maxproj, S, Q
from certificate import trig

def shifted(bits, s):
    return bits << s if s >= 0 else bits >> -s

def dilate(m, cs, D, W):
    n = len(m)
    R = math.ceil(800000 / W) + 4
    pitch = 8 * ((n + 2 * R + 7) // 8)
    padded = np.zeros((n, pitch), np.uint8)
    padded[:, R:R + n] = m
    bits = int.from_bytes(np.packbits(padded, axis=1, bitorder='little').tobytes(), 'little')
    t = np.arange(-R, R + 1, dtype=np.int64) * W
    dx, dy = np.meshgrid(t, t, indexing='ij')
    a, b = cs
    # Every square point relative to the nominal axes has projection <=
    # (1+delta)/2, plus center- and footprint-cell projection uncertainty.
    # For exact nominal projections use a conservative *lower* bound.
    lower = np.maximum(abs(dx * a + dy * b), abs(-dx * b + dy * a)) - 2 * (abs(dx) + abs(dy))
    wall = Q * (S + D) + 2 * W * (abs(a) + abs(b) + 4)
    st = 2 * lower <= wall
    v = [bits]
    out = 0
    for row in range(len(t)):
        inds = np.flatnonzero(st[row])
        if not len(inds):
            continue
        left = int(inds[0]) - R
        span = int(inds[-1] - inds[0]) + 1
        k = span.bit_length() - 1
        while len(v) <= k:
            v.append(v[-1] | v[-1] << (1 << len(v) - 1))
        band = v[k] | v[k] << span - (1 << k)
        out |= shifted(band, (row - R) * pitch + left)
    arr = np.frombuffer((out & (1 << n * pitch) - 1).to_bytes(n * pitch // 8, 'little'), np.uint8).reshape(n, pitch // 8)
    return np.unpackbits(arr, axis=1, bitorder='little')[:, R:R + n].astype(bool)

def freepixel(f, z, W):
    ok = np.ones((len(z), len(z)), bool)
    R = (708 * W + 999) // 1000
    for x, y, a in f:
        xx, yy = (math.floor(x * S), math.floor(y * S))
        lo, hi = np.searchsorted(z, [xx - S, xx + S + 1])
        bt, tp = np.searchsorted(z, [yy - S, yy + S + 1])
        dx = z[lo:hi, None] - xx
        dy = z[None, bt:tp] - yy
        up = maxproj(dx, dy, trig(a), 2) + R
        ok[lo:hi, bt:tp] &= up >= S // 2
    return ok

def run(f, L, W, M, split, known=()):
    z, cs, masks, D, R = domain(f, L, W, M)
    groups = [np.ones((len(z), 1), bool)] if split is None else [z[:, None] < split, z[:, None] >= split]
    free = freepixel(f, z, W)
    rec = []
    for group in groups:
        cover = np.zeros(free.shape, bool)
        for k, m in enumerate(masks):
            sel = m & group
            if sel.any():
                cover |= dilate(sel, cs[k], D, W)
        cover &= free
        count = int(cover.sum())
        rec.append({'pixels': count, 'area_fraction': str(F(count * W * W, S * S)), 'area': count * W * W / S ** 2, 'upper': count * W * W // (S * S), 'surviving_center_cells': int((np.logical_or.reduce(masks) & group).sum())})
    # Known placements must all survive the center masks and fit the aggregate bound.
    cnt = [0] * len(groups)
    observed = []
    for x, y, a in known:
        i, j = (math.floor(x * S / W), math.floor(y * S / W))
        k = round(float(a) * 2 * M / math.pi) % M
        assert masks[k][i, j]
        g = 0 if split is None or z[i] < split else 1
        cnt[g] += 1
        observed.append([i, j, k])
    assert all((r['upper'] >= c for r, c in zip(rec, cnt)))
    return {'box_units': L, 'W': W, 'M': M, 'split': split, 'groups': rec, 'upper': sum((r['upper'] for r in rec)), 'known_counts': cnt, 'surviving_known_centers': len(observed)}
if __name__ == '__main__':
    f = read(Path(sys.argv[1]))
    full = read(Path(sys.argv[2]))
    assert full[:len(f)] == f
    out = []
    for w, m in [(50000, 18), (15000, 45)]:
        t = time.perf_counter()
        r = run(f, 8485536, w, m, 4250000, full[len(f):])
        r['seconds'] = time.perf_counter() - t
        print(w, r['groups'], r['upper'], r['seconds'], flush=True)
        out.append(r)
    result = {'trials': out, 'negative_control': run([], 1250000, 50000, 18, None, [(F('0.625'), F('0.625'), F(0))]), 'positive_control': run([], 2010000, 50000, 18, None, [(F(x), F(y), F(0)) for x in ['0.501', '1.504'] for y in ['0.501', '1.504']])}
    assert result['negative_control']['upper'] == 1 and result['positive_control']['upper'] >= 4
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2))
