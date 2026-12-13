"""One fixed, verified 41-tile exterior; two independently generated pose pools."""
import hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
from refit import checks
from transfer import read, length
from choose import align
from drive import preload
from transfer_patch import serialize, verify
from sites import first_pool, augment, unique
from packing import solve

def good(v):
    return all((r['reason'] == 'ok' for r in v.values()))

def gate():
    s = 2 + 2 ** (-0.5)
    wheel = np.array([[x, y, 0.0] for x in [0.5, s - 0.5] for y in [0.5, s - 0.5]])
    grid = np.array([[3.2 + i + 0.5, j + 0.5, 0.0] for i in range(4) for j in range(4) if (i, j) not in [(1, 1), (2, 1)]])
    f = np.r_[wheel, grid]
    f[:, :2] = f[:, :2] * 1.00002 + 0.01
    L = 7.25
    # Control-only masks guarantee two disjoint chambers. The left mask has
    # diameter below one, hence never accepts two unit-square centers at ANY angle.
    left = lambda p: (abs(p[:, 0] - (s / 2 + 0.01)) < 0.12) & (abs(p[:, 1] - (s / 2 + 0.01)) < 0.12)
    right = lambda p: (p[:, 0] > 4.55) & (p[:, 0] < 5.9) & (abs(p[:, 1] - 1.51) < 0.12)
    mask = lambda p: left(p) | right(p)
    angles = np.deg2rad([0.0, 22.5, 45.0, 67.5])
    pool = first_pool(f, L, angles, mask)
    pool, _, _ = augment(f, L, angles, pool, mask, 3)
    ids, res, _ = solve(pool)
    p = pool[ids]
    v = checks(np.r_[f, p])
    assert good(v) and len(ids) == 3 and (left(p).sum() == 1) and (right(p).sum() == 2)
    return {'fixed': len(f), 'old_counts': [2, 1], 'new_counts': [int(left(p).sum()), int(right(p).sum())], 'old_left_cap_proof': 'diameter sqrt(2)*0.24 < 1', 'new_independent_poses': p.tolist(), 'v20': v, 'pool': len(pool), 'components': res, 'constraint': 'control-only center masks'}

def run(csv, cuts, out):
    out.mkdir(exist_ok=True, parents=True)
    c = next((w['selected'] for w in json.loads(cuts.read_text())['larger_patches'] if w['selected']['synergy'] > 0.02))
    p = align(read(csv, [65])[65])
    deleted = c['A'] + c['B']
    q, dr = preload(p, deleted, length(p), c['both_lower'])
    f = np.delete(q, deleted, axis=0)
    assert good(dr['retained_v20'])
    L = dr['driven_side']
    angles = np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
    base = first_pool(f, L, angles)
    src = serialize(f)
    (out / 'exterior_41.csv').write_bytes(src)
    checks0 = verify(src, len(f))
    assert good(checks0)
    results = {'fixture': gate(), 'frozen': 41, 'target': 65, 'needed': 24, 'box': L, 's13_side': float(length(p)), 'exterior_sha256': hashlib.sha256(src).hexdigest(), 'exterior_v20': checks0, 'pools': []}
    for variant in [1, 2]:
        if variant == 1:
            pool = base
            runs = []
            chains = []
        else:
            pool, runs, chains = augment(f, L, angles, base, runs=12)
        t = time.perf_counter()
        ids, meta, cc = solve(pool, seconds=4.0)
        extra = pool[ids]
        poolname = f'pool{variant}.csv'
        np.savetxt(out / poolname, pool, fmt='%.17g', delimiter=',', header='x,y,angle', comments='')
        full = np.r_[f, extra]
        bb = serialize(full)
        name = f'partial_{len(full)}_pool{variant}.csv' if len(full) < 65 else f'candidate_{len(full)}_pool{variant}.csv'
        (out / name).write_bytes(bb)
        v = verify(bb, len(full))
        assert good(v), v
        upper_ids, outer, outercc = solve(pool, seconds=6.0, proved_only=True)
        upp = sum((s['upper'] for s in outer))
        r = {'variant': variant, 'pool_size': len(pool), 'construction_lengths': runs, 'selected': len(extra), 'upper': upp, 'finite_optimum_proven': upp == len(extra), 'certified_conflict_upper_components': outer, 'components': meta, 'chosen_indices': ids, 'pool_file': poolname, 'file': name, 'full_count': len(full), 'v20': v, 'clique_seconds': time.perf_counter() - t, 'score_offer': False}
        if len(full) >= 65:
            cand = serialize(full[:65])
            s = verify(cand, 65)
            r['candidate_v20'] = s
            if good(s) and all((float(t['side']) < length(p) for t in s.values())):
                (out / 'offer_65.csv').write_bytes(cand)
                r['score_offer'] = True
        results['pools'].append(r)
        (out / 'receipt.json').write_text(json.dumps(results, indent=2))
        print('pool', variant, len(pool), len(extra), upp, [z['pool_size'] for z in meta], runs, flush=True)
if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]))
