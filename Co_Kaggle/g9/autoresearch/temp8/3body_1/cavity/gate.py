"""Weaker necessary condition for arbitrary angles, and a fair fractional-entrant ablation."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
from cavity import menus, joint, PAD
from transfer import read, length, rearrange

def clean(x):
    return None if not np.isfinite(x) else float(x)

def run(D, rows):
    step = 5
    angles = np.deg2rad(np.arange(0, 90, step))
    delta = np.deg2rad(step / 2)
    small = 1 / (np.cos(delta) + np.sin(delta))
    out = []
    for row in rows:
        n = row['n']
        L = row['box']
        q = rearrange(D[n - 1], L, row['offset_fraction'])
        t = time.perf_counter()
        less = -1e-08
        cl = menus(q, angles, L, pad=less, size=small)
        vals = [joint(cl, angles, d, pad=less, sizes=(small, small))[0] for d in range(len(q))]
        refine = []
        for d, v in enumerate(vals):
            if v < -1e-09:
                continue
            fine = np.deg2rad(np.arange(0, 90, 1))
            tile = 1 / (np.cos(np.deg2rad(0.5)) + np.sin(np.deg2rad(0.5)))
            fresh = np.delete(q, d, axis=0)
            m = menus(fresh, fine, L, pad=less, size=tile)
            g, p, _ = joint(m, fine, pad=less, sizes=(tile, tile))
            refine.append({'d': d, 'step_deg': 1, 'inscribed_side': tile, 'max_surplus': clean(g), 'survived': g >= -1e-09})
        out.append({'refined': refine, 'n': n, 'L': L, 'offset': row['offset_fraction'], 'n_with_no_individual_centers': sum((not np.isfinite(v) for v in vals)), 'n_tested': len(vals), 'max_pair_surplus': clean(max(vals)), 'surviving_ejections': sum((v >= -1e-09 for v in vals)), 'relaxed_pad': less, 'side_for_bounding_angle_envelope': small, 'step_deg': step, 'elapsed_s': time.perf_counter() - t})
    return out

def ablate(q, L, angles):
    # Same frozen donor, wall, entrant size and angle menu. Compare (single) adding a small tile
    # with (joint) reseating one unit tile plus adding that same small tile. Bisection is shared across arms; joint keeps the unchanged unit tile's stored pose as a legal extra fallback.
    unit = menus(q, angles, L)
    cache = {}

    def pred(s):
        if s not in cache:
            sm = menus(q, angles, L, size=s)
            single = any(((tag == -1).any() for v, tag in sm))
            moved = None
            if not single:
                for d in range(len(q)):
                    v, p, _ = joint(unit, angles, d, other=sm, sizes=(1.0, s))
                    if v >= 0:
                        moved = {'deletion': d, 'poses': p.tolist(), 'surplus': v}
                        break
            cache[s] = (single, single or bool(moved), moved)
        return cache[s]
    results = []
    for k in (0, 1):
        low, high = (0.0, 1.0)
        wit = None
        for _ in range(7):
            mid = (low + high) / 2
            t = pred(mid)
            if t[k]:
                low = mid
                wit = t[2]
            else:
                high = mid
        results.append([low, high, wit])
    return results
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('csv', type=Path)
    a.add_argument('transfer', type=Path)
    a.add_argument('output', type=Path)
    ar = a.parse_args()
    rows = [json.loads(i) for i in ar.transfer.read_text().splitlines()]
    D = read(ar.csv, {r['n'] - 1 for r in rows})
    t = time.perf_counter()
    r = run(D, rows)
    a = []
    for row in rows:
        if row['offset_fraction'] != [0.5, 0.5]:
            continue
        q = rearrange(D[row['n'] - 1], row['box'], row['offset_fraction'])
        res = ablate(q, row['box'], np.deg2rad(np.arange(0, 90, 5)))
        a.append({'n': row['n'], 'box': row['box'], 'n_donor': len(q), 'single_then_double': res})
        print(row['n'], [(i[0], i[1]) for i in res], flush=True)
    ar.output.write_text(json.dumps({'angle_bound': r, 'fractional_entrant': a, 'seconds': time.perf_counter() - t}, indent=2))
    print('angle_survivors', sum((v['surviving_ejections'] for v in r)), 'worst_surplus', max((v['max_pair_surplus'] for v in r if v['max_pair_surplus'] is not None)))
