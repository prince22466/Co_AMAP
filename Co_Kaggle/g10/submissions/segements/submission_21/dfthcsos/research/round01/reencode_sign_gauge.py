"""Re-encode the same FeMoCo vectors using rotation-wire sign choices."""

import sys
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from pathlib import Path

src = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True)
with np.load(src, allow_pickle=False) as p:
    params = dict(p)
a = params["angle_words"]
edges = params["tree_edges"]
n = len(edges) + 1
last = np.full(n, -1)
for i, (p, c) in enumerate(edges):
    last[[p, c]] = i
assert np.all(last >= 0)
introduced = {0}
for p, c in edges:
    assert p in introduced and c not in introduced
    introduced.add(c)
vectors = reconstruct_u_vectors(a / 64.0, edges)
q = np.arange(128, dtype=int)
cosbit = (q + 32) % 128 >= 64
sinbit = q >= 64
for mode in (
    "identity",
    "cos",
    "sin",
    "upper-small",
    "upper-small-negative",
    "angle-small",
):
    signs = np.zeros((len(a), n), dtype=np.int64)
    words = a.copy()
    g = (
        np.argmax(np.abs(vectors), axis=1) * 0
        if "negative" not in mode
        else (vectors[:, 0] < 0)
    ).astype(np.int64)
    for i, (p, c) in enumerate(edges):
        w = a[:, i]
        s = signs[:, p]
        # All final orbitals carry the same row sign. Intermediate signs are free.
        candidates = []
        for u in (0, 1):
            for v in (0, 1):
                out = (np.where(u ^ v, -w, w) + 64 * (u ^ s)) % 128
                if mode == "identity":
                    metric = (out != w).astype(float)
                elif mode == "cos":
                    metric = cosbit[out] * 2 + sinbit[out] * 0.1
                elif mode == "sin":
                    metric = sinbit[out] * 2 + cosbit[out] * 0.1
                elif mode.startswith("upper-small"):
                    metric = (
                        ((out >> 5) & 1) * 2
                        + ((out >> 6) & 1) * 1.5
                        + ((out >> 4) & 1) * 0.5
                    )
                else:
                    metric = np.minimum(out, 128 - out) / 128.0
                allowed = ((last[p] != i) | (u == g)) & ((last[c] != i) | (v == g))
                candidates.append(
                    (
                        np.where(allowed, metric, np.inf),
                        out,
                        np.full(len(a), u),
                        np.full(len(a), v),
                    )
                )
        k = np.argmin(np.stack([v[0] for v in candidates]), axis=0)
        words[:, i] = np.choose(k, [v[1] for v in candidates])
        signs[:, p] = np.choose(k, [v[2] for v in candidates])
        signs[:, c] = np.choose(k, [v[3] for v in candidates])
    decoded = reconstruct_u_vectors(words / 64.0, edges)
    err = float(np.max(np.abs(decoded - np.where(g[:, None], -vectors, vectors))))
    assert err < 2e-14, (mode, err)
    out = dest / mode
    out.mkdir(exist_ok=True)
    np.savez(out / "submission.npz", **{**params, "angle_words": words})
    print(mode, err, (a != words).sum(), flush=True)
