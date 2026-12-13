"""Matched two-interface phase switches with simultaneous re-growth and a compliant exterior."""
import itertools, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from transfer import read, length
from choose import align
from drive import preload
from cavity import half
from refit import refit, checks
from pilot import center
from transfer_patch import serialize, verify, group
SAFETY = 2e-08

def signs(z):
    return np.where(abs(z) < 3e-12, 0, np.sign(z))

def fit(p, sc, L, pins, allowed=None, limit=220):
    n = len(p)
    R = 0.4
    I, J = cKDTree(p[:, :2]).query_pairs(2 ** 0.5 * (1 + 2 * R) + 0.0001, output_type='ndarray').T
    si, sj = (sc[I], sc[J])
    allowed = np.ones(n, bool) if allowed is None else allowed

    def obj(x):
        q = x.reshape(-1, 3)
        d = q[I, :2] - q[J, :2]
        a, b = (q[I, 2], q[J, 2])
        ca, sa, cb, sb = (np.cos(a), np.sin(a), np.cos(b), np.sin(b))
        ax, ay, bx, by = (np.sum(d * np.c_[ca, sa], 1), np.sum(d * np.c_[-sa, ca], 1), np.sum(d * np.c_[cb, sb], 1), np.sum(d * np.c_[-sb, cb], 1))
        u = b - a
        H = half(u)
        hp = 0.5 * (-np.sin(u) * signs(np.cos(u)) + np.cos(u) * signs(np.sin(u)))
        proj = np.c_[ax, ay, bx, by]
        h1 = si * 0.5 + sj * H
        h2 = sj * 0.5 + si * H
        gap = abs(proj) - np.c_[h1, h1, h2, h2]
        idx = np.argmax(gap, axis=1)
        r = np.arange(len(idx))
        viol = np.maximum(0, SAFETY - gap[r, idx])
        coef = -2 * viol
        sg = signs(proj[r, idx])
        ix = idx == 0
        iy = idx == 1
        jx = idx == 2
        ux = np.select([ix, iy, jx], [ca, -sa, cb], default=-sb)
        uy = np.select([ix, iy, jx], [sa, ca, sb], default=cb)
        g = np.zeros_like(q)
        gx = coef * sg * ux
        gy = coef * sg * uy
        g[:, 0] = np.bincount(I, gx, minlength=n) - np.bincount(J, gx, minlength=n)
        g[:, 1] = np.bincount(I, gy, minlength=n) - np.bincount(J, gy, minlength=n)
        dai = np.where(idx < 2, sg * np.where(ix, ay, -ax) + sj * hp, si * hp)
        daj = np.where(idx < 2, -sj * hp, sg * np.where(jx, by, -bx) - si * hp)
        g[:, 2] = np.bincount(I, coef * dai, minlength=n) + np.bincount(J, coef * daj, minlength=n)
        t = q[:, 2]
        hh = sc * half(t)
        dh = sc * 0.5 * (-np.sin(t) * signs(np.cos(t)) + np.cos(t) * signs(np.sin(t)))
        lo = np.maximum(0.0, hh[:, None] - q[:, :2] + SAFETY)
        hi = np.maximum(0.0, q[:, :2] + hh[:, None] - L + SAFETY)
        g[:, :2] += 2 * (hi - lo)
        g[:, 2] += 2 * (hi + lo).sum(axis=1) * dh
        return (float(viol @ viol + (lo * lo).sum() + (hi * hi).sum()), g.ravel())
    rads = np.tile([R, R, 0.24], (n, 1))
    rads[~allowed] = 0
    low = p - rads
    up = p + rads
    for i, ang in pins.items():
        low[i, 2] = up[i, 2] = ang
    res = minimize(obj, p.ravel(), jac=True, method='L-BFGS-B', bounds=list(zip(low.ravel(), up.ravel())), options={'maxiter': limit, 'ftol': 3e-14, 'gtol': 2e-09, 'maxls': 25})
    q = res.x.reshape(-1, 3)
    return (q, {'iterations': int(res.nit), 'objective': float(res.fun), 'status': str(res.message)})

def measure(q, L):
    I, J = cKDTree(q[:, :2]).query_pairs(2 ** 0.5 + 0.001, output_type='ndarray').T
    from pilot import margin
    h = half(q[:, 2, None])
    return max(float(-margin(q[I], q[J]).min(initial=0)), float((h - q[:, :2]).max()), float((q[:, :2] + h - L).max()), 0.0)

def episode(base, inc, L, A, B, i, j, arm, out, startsize=0.64, optimistic=None):
    q = base.copy()
    useA = 'A' in arm
    useB = 'B' in arm
    active = (A if useA else []) + (B if useB else [])
    pins = {}
    drive = None
    if optimistic is not None:
        q, drive = preload(base, active, inc, optimistic)
    if useA:
        pins[i] = np.pi / 4
        q[i, 2] = np.pi / 4
    if useB:
        pins[j] = 0.0
        q[j, 2] = 0.0
    log = []
    t = time.perf_counter()
    for size in [startsize, 0.76, 0.88, 0.96, 1.0]:
        sc = np.ones(len(q))
        sc[active] = size
        box = L + 0.08 * (1 - size) / (1 - startsize) if drive is None else L + (drive.get('driven_side', L) - L) * (1 - size) / (1 - startsize)
        q, info = fit(q, sc, box, pins)
        log.append({'tile_size': size, 'box': box, **info})
    before = measure(q, L)
    pinned = q.copy()
    q, final = fit(q, np.ones(len(q)), L, {}, limit=340)
    after = measure(q, L)

    def legal(q):
        cap = inc + 0.55
        res = refit(center(q, cap), cap, 0.49, clearance=1e-08)
        if res is None:
            return {'status': 'no_fixed_face_LP_witness'}
        bb = serialize(res[1])
        v = verify(bb, len(q))
        first = None
        if not all((x['reason'] == 'ok' for x in v.values())):
            first = v
            safer = refit(center(q, cap), cap, 0.49, clearance=2e-06)
            if safer is not None:
                bb = serialize(safer[1])
                v = verify(bb, len(q))
        win = all((x['reason'] == 'ok' and float(x['side']) < inc - 1e-09 for x in v.values()))
        r = {'status': 'all_routes_legal' if all((x['reason'] == 'ok' for x in v.values())) else 'v20_rejected', 'v20': v, 'win': win, 'first_rejected': first}
        if win:
            name = f'offer_{len(q)}_{arm}_{out.stem}.csv'
            (out.parent / name).write_bytes(bb)
            r['offer'] = name
        return r
    core = {str(k): float(q[k, 2]) for k in pins}
    return {'arm': arm, 'preload': drive, 'shrunk_tiles': active, 'target': L, 'pinned': {str(k): v for k, v in pins.items()}, 'stages': log, 'pre_release_max_violation': before, 'post_release_max_violation': after, 'final_fit': final, 'cores_after_release': core, 'pinned_refit': legal(pinned), 'released_refit': legal(q), 'seconds': time.perf_counter() - t}

def gate():
    # Two independent artificial local interfaces: a five-square wheel and a
    # 3x3 square ring. Corrupt their center bearings in opposite directions.
    h = 2 + 2 ** (-0.5)
    w = np.array([[x, y, 0.0] for x in [0.5, h - 0.5] for y in [0.5, h - 0.5]] + [[h / 2, h / 2, np.pi / 4]])
    ring = np.array([[x + 3.1, y, 0.0] for x in [0.5, 1.5, 2.5] for y in [0.5, 1.5, 2.5]])
    base = np.r_[w, ring]
    base[:, :2] = base[:, :2] * 1.00001 + 0.01
    i, j = (4, 9)
    wrong = base.copy()
    wrong[i, 2] = 0.0
    wrong[j, 2] = np.pi / 4
    L = 6.2
    ids = np.zeros(len(base), bool)
    ids[[i, j]] = True
    records = []
    for arm in ['none', 'A', 'B', 'AB']:
        q = wrong.copy()
        q[i, 2] = np.pi / 4 if 'A' in arm else 0.0
        q[j, 2] = 0.0 if 'B' in arm else np.pi / 4
        pins = {i: q[i, 2], j: q[j, 2]}
        q, diag = fit(q, np.ones(len(q)), L, pins, ids)
        v = checks(q)
        records.append({'arm': arm, 'v20': v, 'max_violation': measure(q, L), 'correct': all((x['reason'] == 'ok' for x in v.values()))})
    assert [r['correct'] for r in records] == [False, False, False, True]
    return records

def main(src, cuts, out):
    selection = json.loads(cuts.read_text())
    c = selection['selected']
    p = align(read(src, [65])[65])
    inc = length(p)
    L = inc - 0.0001
    rows = []
    control = gate()
    old = verify(group(src, 65), 65)
    for arm in ['none', 'A', 'B', 'AB']:
        r = episode(p, inc, L, c['A'], c['B'], c['axis_to_diamond'], c['diamond_to_axis'], arm, out)
        rows.append(r)
        out.write_text(json.dumps({'artificial_control': control, 'source_v20': old, 'n': 65, 'trials': rows}, indent=2))
        print(arm, r['post_release_max_violation'], r['released_refit'].get('v20', {}).get('decimal'), r['seconds'], flush=True)

def wide(src, cuts, out):
    selection = json.loads(cuts.read_text())
    c = next((w['selected'] for w in selection['larger_patches'] if w['selected']['synergy'] > 0.02))
    p = align(read(src, [65])[65])
    inc = length(p)
    L = inc - 0.0001
    rows = []
    for arm in ['none', 'A', 'B', 'AB']:
        relaxed = {'none': inc, 'A': c['A_lower'], 'B': c['B_lower'], 'AB': c['both_lower']}[arm]
        r = episode(p, inc, L, c['A'], c['B'], c['axis_to_diamond'], c['diamond_to_axis'], arm, out, optimistic=relaxed)
        rows.append(r)
        out.write_text(json.dumps({'n': 65, 'selected': c, 'trials': rows}, indent=2))
        print('wider', arm, r['preload']['status'], r['preload'].get('room_used'), r['post_release_max_violation'], r['released_refit'].get('v20', {}).get('decimal'), flush=True)
if __name__ == '__main__':
    (wide if len(sys.argv) > 4 and sys.argv[4] == 'wide' else main)(*map(Path, sys.argv[1:4]))
