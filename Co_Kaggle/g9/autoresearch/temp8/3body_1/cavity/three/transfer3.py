"""Top-ranked intact donor only; limited to eight connected two-ejections."""
import csv, itertools, json, sys, time
from pathlib import Path
import numpy as np
from transfer import read, rearrange, length
from refit import checks
from triple import solve
from disk_bound import bound

def run(csvpath, ranked, out):
    src = json.loads(ranked.read_text())[0]
    n = src['n']
    L = src['L']
    q = rearrange(read(csvpath, {n - 1})[n - 1], L, [0.5, 0.5])
    center = np.array(src['center'])
    ds = np.linalg.norm(q[:, :2] - center, axis=1)
    pairs = []
    for i, j in itertools.combinations(np.flatnonzero(ds < 2.1), 2):
        dij = np.linalg.norm(q[i, :2] - q[j, :2])
        if dij <= 1.55:
            pairs.append((ds[i] + ds[j], int(i), int(j), float(dij)))
    pairs.sort()
    rows = []
    for rank, (_, i, j, g) in enumerate(pairs[:8]):
        f = np.delete(q, [i, j], axis=0)
        menu = list(np.deg2rad(np.arange(0.0, 90.0, 15.0)))
        for a in [q[i, 2] % (np.pi / 2), q[j, 2] % (np.pi / 2), src['angle']]:
            if all((abs(np.sin(2 * (a - b))) > 1e-05 for b in menu)):
                menu.append(a)
        menu = np.array(sorted(menu))
        t = time.perf_counter()
        r = solve(f, L, menu, seconds=1.0, verify=lambda p: checks(np.r_[f, p]))
        r.update(rank=rank, deleted=[i, j], n_target=n, n_frozen=len(f), box=L, donor_pair_distance=g, menu_radians=menu.tolist(), elapsed_s=time.perf_counter() - t)
        # Independent center-only all-bearing outer relaxation, not the triple solver.
        r['disk_bounds'] = []
        for step in [0.08, 0.04, 0.02]:
            d = bound(f, L, step)
            r['disk_bounds'].append(d)
            if d['status'] != 'triangle_unresolved':
                break
        if r['witness_poses'] is not None:
            cand = np.r_[f, r['witness_poses']]
            name = out.parent / f'offer_{n}_{i}_{j}.csv'
            with name.open('w') as stream:
                w = csv.writer(stream)
                w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
                w.writerows([[n * (n - 1) // 2 + k, n, k, *[format(u, '.16g') for u in pose]] for k, pose in enumerate(cand)])
            r['offer'] = name.name
        print(rank, [i, j], r['by_status'], [(b['cells'], b['status']) for b in r['disk_bounds']], flush=True)
        rows.append(r)
    hid = np.argsort(ds)[:3]
    f = np.delete(q, hid, axis=0)
    m = np.array([q[i, 2] % (np.pi / 2) for i in hid])
    restored = solve(f, L, m, seconds=2.0, verify=lambda p: checks(np.r_[f, p]))
    assert restored['witness_v20']
    normalized = out.parent / 'normalized_donor.csv'
    with normalized.open('w') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        w.writerows([[(n - 1) * (n - 2) // 2 + k, n - 1, k, *[format(u, '.16g') for u in pose]] for k, pose in enumerate(q)])
    out.write_text(json.dumps({'ranking_winner': src, 'initial_full_donor_v20': checks(q), 'matched_recovery': {'hidden': hid.tolist(), 'menu': m.tolist(), 'result': restored}, 'trials': rows}, indent=2))
if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
