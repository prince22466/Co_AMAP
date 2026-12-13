"""Contact-event pose generation without donor vacancies, original phase labels, or per-hole quotas."""
import numpy as np
from scipy.spatial import cKDTree
from cavity import vertices, half
from pilot import margin
PAD = 3e-07

def legal(q, f, L, mask=None):
    if len(q) == 0:
        return q
    h = half(q[:, 2, None])
    use = ((q[:, :2] - h >= 1e-08) & (q[:, :2] + h <= L - 1e-08)).all(axis=1)
    if mask is not None:
        use &= mask(q)
    if len(f):
        x = cKDTree(q[:, :2]).sparse_distance_matrix(cKDTree(f[:, :2]), np.sqrt(2) + 1e-07, output_type='ndarray')
        i, j = (x['i'], x['j'])
        use[i[margin(q[i], f[j]) < 2e-08]] = False
    return q[use]

def unique(q):
    if len(q) == 0:
        return np.empty((0, 3))
    _, I = np.unique(np.round(q, 7), axis=0, return_index=True)
    return np.asarray(q)[np.sort(I)]

def events(f, L, angles, mask=None):
    arr = []
    for a in angles:
        pts, tag = vertices(f, a, L, pad=PAD)
        p = pts[tag == -1]
        arr.append(np.c_[p, np.full(len(p), a)])
    return unique(legal(np.concatenate(arr), f, L, mask))

def first_pool(f, L, angles, mask=None):
    # Contact events on fixed geometry, plus one/two lattice steps along that
    # candidate's *own* bearing. Every such translation is collision-checked.
    raw = events(f, L, angles, mask)
    q = [raw]
    a = raw[:, 2]
    x = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))] * (1 + PAD)
    y = np.c_[-np.sin(a), np.cos(a), np.zeros(len(a))] * (1 + PAD)
    for u, v in [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
        q.append(raw + u * x + v * y)
    return unique(legal(np.concatenate(q), f, L, mask))

def augment(f, L, angles, pool, mask=None, runs=12):
    rng = np.random.default_rng(57691)
    new = []
    lengths = []
    chains = []
    for r in range(runs):
        g = f.copy()
        seq = []
        v = np.array([np.cos(r * np.pi / 6), np.sin(r * np.pi / 6)])
        fav = angles[r % len(angles)]
        for k in range(27):
            candidates = events(g, L, angles, mask)
            if not len(candidates):
                break
            # Rank compact frontier poses along deterministic sweep directions,
            # interleave mild angle biases. Do not prescribe either hole's count.
            score = candidates[:, :2] @ v + 0.33 * abs(np.sin(2 * (candidates[:, 2] - fav))) + rng.uniform(0, 0.15 if r % 3 else 0.01, len(candidates))
            ix = np.argsort(score, kind='stable')
            ii = ix[0]
            pose = candidates[ii]
            seq.append(pose)
            g = np.r_[g, pose[None, :]]
            # Retain selected pose plus alternative legal contact events. Capping
            # optional branches keeps this lower-bound experiment bounded.
            new.extend(candidates[ix[:3]])
        lengths.append(len(seq))
        chains.append(np.array(seq).reshape(-1, 3))
    return (unique(np.r_[pool, np.array(new).reshape(-1, 3)]), lengths, chains)
