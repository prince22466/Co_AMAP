"""Fit grouped 7-bit FeMoCo angle toggles with zero additional lookup Toffolis.

Each trial toggles one output bit of raw angle j iff public address bit 10
is 1. Its changes to the adjacent batch-delta maps are ordinary CNOTs.
Screen true grouped E2; no circuit/official pass is claimed by this diagnostic.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lattice import features, fit, getY


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verifier", type=Path, required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--channels", type=int, default=44)
    a.add_argument("--profile-top", type=int, default=4)
    o = a.parse_args()
    sys.path.insert(0, str(o.verifier.resolve().parent))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as rec
    from dfthcsos.verify import load_inputs

    m = load_inputs(o.input)
    d = np.load(o.input, allow_pickle=False)
    words = d["angle_words"]
    edges = d["tree_edges"]
    r, b, _ = m.w.shape
    c = o.channels
    n = 76
    K = n - 1
    p, q = np.tril_indices(n)
    sc = np.where(p == q, 1, np.sqrt(2))
    D = len(p)
    P = features(rec(words[n:] / 64, edges), p, q, sc).reshape(r, b, D)
    T = (
        m.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]]
        * sc[:, None]
        * sc[None, :]
    )
    I = (p == q).astype(float)
    S = m.S[p, q] * sc
    T += 0.5 * (np.outer(I, S) + np.outer(S, I))
    W = fit(P, T, m.w, c, 150)
    Y = getY(P, W)
    flat = Y.reshape(-1, D)
    E = flat.T @ flat - T
    pre = float(np.linalg.norm(E))
    mask = (np.arange(len(words)) & 1024) != 0
    if mask[:n].any():
        raise ValueError("one-body words would be changed")
    active = np.flatnonzero(mask[n:].reshape(r, b).any(axis=1))
    oldY = Y[active].reshape(-1, D)
    a0 = oldY @ E
    allvals = []
    for j in range(K):
        w = words[mask].copy()
        w[:, j] ^= 1
        Pnew = P.copy()
        Pnew.reshape(-1, D)[mask[n:]] = features(rec(w / 64, edges), p, q, sc)
        dy = getY(Pnew[active], W[active]).reshape(-1, D) - oldY
        # If deltaY is thin, delta(E)=Z.T J Z (Z=[oldY;deltaY], J=[[0,I],[I,I]]).
        Z = np.vstack([oldY, dy])
        JZ = np.vstack([dy, oldY + dy])
        L = JZ @ Z.T
        cross = 4 * np.einsum("ij,ij->", dy, a0) + 2 * np.einsum("ij,ij->", dy, dy @ E)
        gain = cross + np.einsum("ij,ji->", L, L)
        e2 = np.sqrt(pre * pre + gain)
        # Verify the full physical residual independently for each trial.
        ff = getY(Pnew, W).reshape(-1, D)
        measured = float(np.linalg.norm(ff.T @ ff - T))
        if abs(e2 - measured) > 1e-10:
            raise ValueError("mismatch")
        allvals.append([j, measured])
        if j % 10 == 0:
            print(j, measured, flush=True)
    ordered = sorted(allvals, key=lambda x: x[1])
    control = fit(P, T, W, c, 20)
    cc = getY(P, control).reshape(-1, D)
    controlerr = float(np.linalg.norm(cc.T @ cc - T))
    polished = []
    for j, initial in ordered[: o.profile_top]:
        w = words[mask].copy()
        w[:, j] ^= 1
        PP = P.copy()
        PP.reshape(-1, D)[mask[n:]] = features(rec(w / 64, edges), p, q, sc)
        newW = fit(PP, T, W, c, 20)
        yy = getY(PP, newW).reshape(-1, D)
        polished.append([j, initial, float(np.linalg.norm(yy.T @ yy - T))])
    result = {
        "shape": [r, b, c],
        "selected_rows": int(mask.sum()),
        "affine_selector": "public address bit 10",
        "bits": 7,
        "bit_toggled": 0,
        "width_j": 5,
        "fixed_weight_control_e2_ha": pre,
        "all_fixed_weight_trials": allvals,
        "matched_weight_polish_control_e2_ha": controlerr,
        "twenty_sweep_psd": polished,
        "action_cost": "at most two additional CNOTs distributed across adjacent delta circuits; no extra scratch or Toffoli. No circuit emitted.",
    }
    o.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["twenty_sweep_psd"], flush=True)


if __name__ == "__main__":
    main()
