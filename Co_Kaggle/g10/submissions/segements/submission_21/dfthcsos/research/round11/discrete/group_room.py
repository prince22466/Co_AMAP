"""Numerical single-block oracle for a native FeMoCo lattice training checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from lattice import features, getY


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verifier", type=Path, required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--scratch", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    o = a.parse_args()
    sys.path.insert(0, str(o.verifier.resolve().parent))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from dfthcsos.verify import load_inputs

    m = load_inputs(o.input)
    w = np.load(o.scratch, allow_pickle=False)
    U = reconstruct_u_vectors(
        w["words"].reshape(-1, 75) / 64,
        np.load(o.input, allow_pickle=False)["tree_edges"],
    )
    W = w["weights"]
    r, b, c = W.shape
    p, q = np.tril_indices(76)
    sc = np.where(p == q, 1, np.sqrt(2))
    D = len(p)
    P = features(U, p, q, sc).reshape(r, b, D)
    Y = getY(P, W)
    flat = Y.reshape(-1, D)
    E = (
        m.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]]
        * sc[:, None]
        * sc[None, :]
    )
    I = (p == q).astype(float)
    S = m.S[p, q] * sc
    E += 0.5 * (np.outer(I, S) + np.outer(S, I))
    E -= flat.T @ flat
    pre = float(np.linalg.norm(E))
    res = []
    for i in range(r):
        H = E + Y[i].T @ Y[i]
        e, V = eigsh(
            H,
            k=c + 1,
            which="LA",
            v0=np.random.default_rng(42).standard_normal(D),
            tol=1e-12,
        )
        sort = np.argsort(e)[::-1]
        ev = e[sort]
        K = V[:, sort[:c]]
        fits = (K * np.maximum(ev[:c], 0)) @ K.T
        res.append(
            {
                "group": i,
                "optimistic_e2_ha": float(np.linalg.norm(H - fits)),
                "eigen_residual_max": float(
                    np.linalg.norm(H @ K - K * ev[:c], axis=0).max()
                ),
                "eigenvalue_split": float(ev[c - 1] - ev[c]),
            }
        )
    out = {
        "shape": [r, b, c],
        "achieved_ha": pre,
        "linear_algebra": "retained c largest positive eigenmodes; unconstrained 2926-component channels, other groups fixed",
        "cases": res,
    }
    o.out.write_text(json.dumps(out, indent=2) + "\n")
    print([(u["group"], u["optimistic_e2_ha"]) for u in res], flush=True)


if __name__ == "__main__":
    main()
