"""Score exact seven-bit coordinate proposals after profiling out the complete within-group PSD covariance."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from lattice import features, fit, getY


def topvals(H, c):
    return np.maximum(
        eigh(
            H,
            subset_by_index=(len(H) - c, len(H) - 1),
            eigvals_only=True,
            check_finite=False,
        ),
        0.0,
    )


def profiled_row(P, Wi, words, row, edges, p, q, scale, T, c, rec):
    # Optimize rank-c PSD weights exactly against fixed other groups.
    B, _D = P.shape
    M = len(edges)
    keep = np.arange(B) != row
    Z = P[keep]
    Q = solve_triangular(cholesky(Z @ Z.T, lower=True), Z, lower=True)
    words0 = words[row]
    step = np.tile(words0, (1 + 2 * M, 1))
    aj = np.arange(M)
    step[1 + aj, aj] = (words0 + 1) % 128
    step[1 + M + aj, aj] = (words0 - 1) % 128
    feat = features(rec(step / 64, edges), p, q, scale)
    dot = feat @ Q.T
    U = feat - dot @ Q
    nrm = np.linalg.norm(U, axis=1)
    if nrm.min() < 1e-8:
        raise ValueError("rank deficiency")
    U /= nrm[:, None]
    Qt = Q @ T
    K = Qt @ Q.T
    diag = np.einsum("ij,ij->i", U @ T, U)
    arrow = U @ Qt.T
    E = np.empty((B, B))
    E[:-1, :-1] = K
    f = np.empty(len(feat))
    for j in range(len(f)):
        E[:-1, -1] = E[-1, :-1] = arrow[j]
        E[-1, -1] = diag[j]
        spectrum = topvals(E, c)
        f[j] = spectrum @ spectrum
    j = int(np.argmax(f))
    E[:-1, -1] = E[-1, :-1] = arrow[j]
    E[-1, -1] = diag[j]
    v, V = eigh(E, subset_by_index=(B - c, B - 1), check_finite=False)
    A = V * np.sqrt(np.maximum(v, 0))
    elems = np.vstack([Q, U[j]])
    # undo orthonormalization; work in the new physical dictionary
    PP = P.copy()
    PP[row] = feat[j]
    C = cholesky(PP @ PP.T, lower=True)
    W = solve_triangular(
        C.T, solve_triangular(C, (PP @ elems.T) @ A, lower=True), lower=False
    )
    return {
        "word": step[j],
        "weights": W,
        "improvement": float(f[j] - f[0]),
        "index": j,
        "feature": feat[j],
        "tested": len(f) - 1,
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verifier", type=Path, required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--channels", type=int, default=44)
    a.add_argument("--rows-per-group", type=int, default=2)
    a.add_argument("--seed", type=int, default=614)
    a.add_argument("--log-moves", action="store_true")
    a.add_argument("--scratch", type=Path)
    args = a.parse_args()
    sys.path.insert(0, str(args.verifier.resolve().parent))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as rec
    from dfthcsos.verify import load_inputs

    data = load_inputs(args.input)
    n = data.num_orbitals
    r, b, _ = data.w.shape
    c = args.channels
    p, q = np.tril_indices(n)
    scale = np.where(p == q, 1.0, np.sqrt(2))
    E = (
        data.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]]
        * scale[:, None]
        * scale[None, :]
    )
    I = (p == q).astype(float)
    S = data.S[p, q] * scale
    E += 0.5 * (np.outer(I, S) + np.outer(S, I))
    with np.load(args.input, allow_pickle=False) as f:
        words = f["angle_words"][n:].reshape(r, b, n - 1).copy()
        edges = f["tree_edges"].copy()
    P = features(rec(words.reshape(-1, n - 1) / 64, edges), p, q, scale).reshape(
        r, b, -1
    )
    original = words.copy()
    rng = np.random.default_rng(args.seed)
    W = fit(P, E, data.w, c, 60)
    Y = getY(P, W)
    rngrows = [rng.permutation(b) for rg in range(r)]
    result = {"shape": [r, b, c], "seed": args.seed, "init_sweeps": 60, "rounds": []}
    for it in range(args.rounds):
        Y = getY(P, W)
        flat = Y.reshape(-1, len(p))
        res = E - flat.T @ flat
        before = float(np.linalg.norm(res))
        moves = []
        for rg in range(r):
            Tg = res + Y[rg].T @ Y[rg]
            for j in rngrows[rg][
                it * args.rows_per_group : (it + 1) * args.rows_per_group
            ]:
                z = profiled_row(
                    P[rg], W[rg], words[rg], j, edges, p, q, scale, Tg, c, rec
                )
                olderr = float(np.linalg.norm(Tg - Y[rg].T @ Y[rg]))
                y_old = Y[rg].copy()
                oldP = P[rg, j].copy()
                oldW = W[rg].copy()
                P[rg, j] = z["feature"]
                W[rg] = z["weights"]
                Y[rg] = W[rg].T @ P[rg]
                newerr = float(np.linalg.norm(Tg - Y[rg].T @ Y[rg]))
                if newerr > olderr + 1e-11:
                    raise ValueError(("nonmonotone", newerr, olderr))
                if newerr > olderr:
                    P[rg, j] = oldP
                    W[rg] = oldW
                    Y[rg] = y_old
                    continue
                words[rg, j] = z["word"]
                moves.append(
                    [
                        int(rg),
                        int(j),
                        int(z["index"]),
                        float(z["improvement"]),
                        olderr,
                        newerr,
                    ]
                )
            res = Tg - Y[rg].T @ Y[rg]
        checkP = features(
            rec(words.reshape(-1, n - 1) / 64, edges), p, q, scale
        ).reshape(r, b, -1)
        flat = getY(checkP, W).reshape(-1, len(p))
        after = float(np.linalg.norm(E - flat.T @ flat))
        if abs(after - np.linalg.norm(res)) > 2e-10:
            raise ValueError("objective mismatch")
        rr = {
            "iteration": it,
            "pre": before,
            "after": after,
            "moves": moves,
            "changed_words": int(np.count_nonzero(words != original)),
        }
        if not args.log_moves:
            rr["accepted_or_refit_count"] = len(rr.pop("moves"))
        result["rounds"].append(rr)
        print(it, before, after, rr["changed_words"], flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        if args.scratch:
            np.savez(args.scratch, words=words, weights=W)
        if after < 0.01999:
            break


if __name__ == "__main__":
    main()
