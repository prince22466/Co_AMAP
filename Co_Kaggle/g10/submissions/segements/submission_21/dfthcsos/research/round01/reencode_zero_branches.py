"""Remove angle words applied to branches with exactly zero incoming amplitude."""

import sys
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from pathlib import Path

src = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True)
with np.load(src, allow_pickle=False) as p:
    params = dict(p)
a = params["angle_words"]
edges = params["tree_edges"]
n = len(edges) + 1
zero = np.ones((len(a), n), bool)
zero[:, 0] = False
free = np.zeros_like(a, dtype=bool)
introduced = {0}
for i, (p, c) in enumerate(edges):
    assert p in introduced and c not in introduced
    introduced.add(c)
    free[:, i] = zero[:, p]
    zero[:, c] = zero[:, p] | ((a[:, i] % 64) == 0)
    zero[:, p] |= (a[:, i] % 64) == 32
v = reconstruct_u_vectors(a / 64.0, edges)
outside = np.arange(len(a))
for mode in ("zero-fill", "lower-fill", "upper-fill", "conditional-fill"):
    b = a.copy()
    for i in range(len(edges)):
        mask = free[:, i]
        if mode == "zero-fill":
            b[mask, i] = 0
        elif mode == "lower-fill":
            b[mask, i] = a[(outside[mask] // 16) * 16, i]
        elif mode == "upper-fill":
            b[mask, i] = a[outside[mask] % 16, i]
        else:
            k = outside[mask] & ~1
            q = k + 1
            other = np.minimum(np.where(k == outside[mask], q, k), len(a) - 1)
            b[mask, i] = a[other, i]
    err = np.max(np.abs(v - reconstruct_u_vectors(b / 64.0, edges)))
    assert err < 2e-14
    out = dest / mode
    out.mkdir(exist_ok=True)
    np.savez(out / "submission.npz", **{**params, "angle_words": b})
    print(mode, free.sum(), (a != b).sum(), float(err), flush=True)
