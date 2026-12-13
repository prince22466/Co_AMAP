"""Transfer gate: drop each donor tile in turn, then globally reseat two."""
import argparse, csv, json, math, time, sys
from pathlib import Path
import numpy as np
from cavity import menus, joint, half, PAD
from controls import valid
from refit import checks

def length(q):
    h = half(q[:, 2, None])
    return max((q[:, :2] + h).max(axis=0) - (q[:, :2] - h).min(axis=0))

def rearrange(p, L, frac):
    p = p.copy()
    p[:, :2] *= 1 + 2e-08
    h = half(p[:, 2, None])
    lo = (p[:, :2] - h).min(axis=0)
    span = (p[:, :2] + h).max(axis=0) - lo
    p[:, :2] = p[:, :2] - lo + PAD + (L - 2 * PAD - span) * np.asarray(frac)
    return p

def read(path, ns):
    data = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            n = int(r['n'])
            if n in ns:
                data.setdefault(n, []).append([float(r[k]) for k in ('x', 'y', 'angle')])
    return {n: np.array(p) for n, p in data.items()}

def test(p, inc, n, tag, out, step):
    L = inc - 0.0001
    pad = PAD
    q = rearrange(p, L, tag)
    angles = np.deg2rad(np.arange(0, 90, step))
    t = time.perf_counter()
    cloud = menus(q, angles, L, pad)
    vmax = -math.inf
    details = None
    success = []
    available = 0
    for d in range(len(p)):
        val, pose, cnt = joint(cloud, angles, d, pad)
        if cnt:
            available += 1
        if val > vmax:
            vmax = val
            details = {'deletion': d, 'poses': pose.tolist()}
        if val >= -1e-10:
            witness = np.r_[np.delete(q, d, axis=0), pose]
            c = checks(witness)
            win = valid(c) and all((float(v['side']) < inc for v in c.values()))
            r = {'d': d, 'v20': c, 'proper_win': win}
            success.append(r)
            if win and out:
                fname = out / f'offer_{n}_{tag[0]}_{tag[1]}_{d}.csv'
                with fname.open('w') as f:
                    w = csv.writer(f)
                    w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
                    w.writerows([[n * (n - 1) // 2 + j, n, j, *[format(u, '.16g') for u in row]] for j, row in enumerate(witness)])
                r['offer'] = fname.name
    return {'n': n, 'box': L, 's13_side': inc, 'step_deg': step, 'offset_fraction': tag, 'ejections': len(p), 'ejections_with_any_free_bearing': available, 'best_two_tile_separation_surplus': None if not np.isfinite(vmax) else vmax, 'best_configuration': details, 'completed_s': time.perf_counter() - t, 'certified': success}

def main():
    a = argparse.ArgumentParser()
    a.add_argument('csv', type=Path)
    a.add_argument('out', type=Path)
    a.add_argument('--n', type=int, nargs='+', default=[12, 20, 29, 39])
    a.add_argument('--step', type=int, default=5)
    a.add_argument('--offsets', choices=['five', 'center'], default='five')
    args = a.parse_args()
    D = read(args.csv, {k for n in args.n for k in (n - 1, n)})
    offs = [(0.5, 0.5), (0, 0), (0, 1), (1, 0), (1, 1)] if args.offsets == 'five' else [(0.5, 0.5)]
    with args.out.open('w') as f:
        for n in args.n:
            inc = float(length(D[n])) if n in D else math.ceil(math.sqrt(n))
            p = D[n - 1]
            assert length(p) < inc - 0.0001
            for tag in offs:
                r = test(p, inc, n, tag, args.out.parent, args.step)
                f.write(json.dumps(r) + '\n')
                f.flush()
                print(n, tag, r['best_two_tile_separation_surplus'], len(r['certified']), round(r['completed_s'], 2), flush=True)
if __name__ == '__main__':
    main()
