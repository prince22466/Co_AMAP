"""Anti-corruption control on a true S13 layout. No comparison to the leaderboard."""
import argparse, json, math
from pathlib import Path
import numpy as np
from cavity import menus, joint, free_sets
from transfer import read, length, rearrange
from refit import checks
from controls import valid

def run(D):
    p = D[38].copy()
    p[:, :2] *= 1.00012
    L = length(p) + 0.0005
    p = rearrange(p, L, (0.5, 0.5))
    v = checks(p)
    assert valid(v)
    angle = np.deg2rad(np.arange(0, 90, 5))
    i, j = np.triu_indices(38, 1)
    dist = np.linalg.norm(p[i, :2] - p[j, :2], axis=1)
    mixed = np.abs(np.sin(2 * (p[i, 2] - p[j, 2]))) > 0.8
    order = np.flatnonzero(mixed)
    order = order[np.argsort(dist[order], kind='stable')]
    used = set()
    out = []
    for b in order:
        x, y = (int(i[b]), int(j[b]))
        if x in used or y in used:
            continue
        used |= {x, y}
        f = np.delete(p, [x, y], axis=0)
        cloud = menus(f, angle, L)
        pairmargin, pair, _ = joint(cloud, angle)
        assert pairmargin >= 0
        two = checks(np.r_[f, pair])
        assert valid(two)
        # Wrong-location blocker: nearest legal individual center to the midpoint of the two removed tiles.
        # Held-out squares choose the damaged region and decoy, never fed to the joint repair itself.
        free = free_sets(cloud, None)
        allp = np.concatenate([np.c_[v, np.full(len(v), a)] for v, a in zip(free, angle)])
        mid = (p[x, :2] + p[y, :2]) / 2
        decoy = allp[np.argmin(np.linalg.norm(allp[:, :2] - mid, axis=1))]
        bad = np.r_[f, decoy[None, :]]
        decoycert = checks(bad)
        assert valid(decoycert)
        seq = menus(bad, angle, L)
        cloud_one = free_sets(seq, None)
        one = None
        for a, pts in zip(angle, cloud_one):
            if len(pts):
                one = checks(np.r_[bad, [[*pts[0], a]]])
                break
        out.append({'n': 38, 'box': L, 'hidden': [x, y], 'decoy': decoy.tolist(), 'decoy_v20': decoycert, 'repaired_by_joint': two, 'insert_only': one, 'joint_surplus': pairmargin, 'joint_poses': pair.tolist(), 'corruption_source': 'nearest feasible vertex to midpoint of removed nearest mixed pair'})
        if len(out) == 4:
            break
    return {'original_dilated_reference': v, 'trials': out}
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('csv', type=Path)
    a.add_argument('out', type=Path)
    ar = a.parse_args()
    r = run(read(ar.csv, {38}))
    ar.out.write_text(json.dumps(r, indent=2))
    print([(x['hidden'], valid(x['repaired_by_joint']), valid(x['insert_only'])) for x in r['trials']])
