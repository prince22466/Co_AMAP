"""FeMoCo only. Alternating grouped PSD fits and exact seven-bit coordinate moves."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


def fit(P, target, weights, c, sweeps):
    r, b, d = P.shape
    val, vec = np.linalg.eigh(P @ P.transpose(0, 2, 1))
    if val.min() < 1e-10:
        raise ValueError("deficient dictionary")
    inv = (vec / np.sqrt(val[:, None, :])) @ vec.transpose(0, 2, 1)
    sqrt = (vec * np.sqrt(val[:, None, :])) @ vec.transpose(0, 2, 1)
    F = inv @ P
    G = (
        (F.reshape(-1, d) @ F.reshape(-1, d).T)
        .reshape(r, b, r, b)
        .transpose(0, 2, 1, 3)
    )
    Y = sqrt @ weights
    cov = Y @ Y.transpose(0, 2, 1)
    H = (F @ target) @ F.transpose(0, 2, 1)
    for i in range(r):
        for j in range(r):
            if i != j:
                H[i] -= G[i, j] @ cov[j] @ G[i, j].T
    for _ in range(sweeps):
        for i in range(r):
            v, q = eigh(H[i], subset_by_index=(b - c, b - 1), check_finite=False)
            new = (q * np.maximum(v, 0.0)) @ q.T
            ch = new - cov[i]
            cov[i] = new
            for j in range(r):
                if i != j:
                    H[j] -= G[j, i] @ ch @ G[j, i].T
    v, q = np.linalg.eigh(cov)
    return inv @ (q[:, :, -c:] * np.sqrt(np.maximum(0.0, v[:, None, -c:])))


def features(u, p, q, scale):
    return u[..., p] * u[..., q] * scale


def getY(P, w):
    return w.transpose(0, 2, 1) @ P


def discrete(P, W, words, edges, target, p, q, scale, rows, cap, rec):
    r, b, D = P.shape
    Y = getY(P, W)
    A = Y.reshape(-1, D)
    E = A.T @ A - target
    old = float(np.linalg.norm(E))
    x0 = W @ Y

    # Pair symmetry turns the dot of a projector with a packed vector into u.T M u.
    def sym(packed):
        out = np.zeros((len(packed), len(edges) + 1, len(edges) + 1))
        out[:, p, q] = out[:, q, p] = packed / scale
        return out

    # Only shortlisted proposals need the costly exact E action.
    idx = rows
    X = x0.reshape(-1, D)[idx]
    Xnorm = (X * X).sum(1)
    H = sym(X @ E)
    Xs = sym(X)
    wi2 = (W.reshape(r * b, -1)[idx] ** 2).sum(1)
    choices = []
    cols = np.arange(len(edges))
    M = len(cols)
    for z, i in enumerate(idx):
        word = words.reshape(-1, M)[i]
        trials = np.tile(word, (2 * M + 1, 1))
        trials[1 + cols, cols] = (word + 1) % 128
        trials[1 + M + cols, cols] = (word - 1) % 128
        U = rec(trials.astype(float) / 64, edges)
        H0 = np.einsum("ij,ij->i", U @ H[z], U)
        H0 = H0[1:] - H0[0]
        hv = np.einsum("ij,ij->i", U @ Xs[z], U)
        hv = hv[1:] - hv[0]
        # All reconstructed rows have unit norm; <P(u),P(v)>=(u.v)^2.
        dp2 = np.maximum(0, 2 * (1 - (U[1:] @ U[0]) ** 2))
        d = wi2[z]
        proxy = (
            4 * H0 + 2 * Xnorm[z] * dp2 + 2 * hv**2 + 4 * d * hv * dp2 + d * d * dp2**2
        )
        # q=2*d*dp.T E dp >= -2*d*||E||_F*||dp||^2; use this cheap necessary test.
        keep = np.flatnonzero((proxy - 2 * d * old * dp2 < -1e-15) & (dp2 > 1e-14))
        if not len(keep):
            continue
        take = keep[np.argsort(proxy[keep])[:3]]
        for k in take:
            choices.append(
                (
                    float(proxy[k]),
                    int(i),
                    int(k % M),
                    1 if k < M else -1,
                    features(U[1 + k], p, q, scale),
                )
            )
    choices.sort(key=lambda t: t[0])
    accepted = []
    tried = 0
    changed = set()
    for _, i, j, dw, new in choices:
        if len(accepted) >= cap:
            break
        if i in changed:
            continue
        rr, bb = divmod(i, b)
        wi = W[rr, bb]
        v = wi @ Y[rr]
        d = wi @ wi
        dp = new - P[rr, bb]
        n = dp @ dp
        s = dp @ v
        # Exact difference of ||E||^2 after E += v dp.T + dp v.T + d dp dp.T.
        Ed = E @ dp
        delta = (
            4 * (v @ Ed)
            + 2 * d * (dp @ Ed)
            + 2 * (v @ v) * n
            + 2 * s * s
            + 4 * d * s * n
            + d * d * n * n
        )
        tried += 1
        if delta >= -1e-15:
            continue
        u = v + 0.5 * d * dp
        E += np.outer(dp, u) + np.outer(u, dp)
        Y[rr] += np.outer(wi, dp)
        P[rr, bb] = new
        words[rr, bb, j] = (words[rr, bb, j] + dw) % 128
        accepted.append((i, j, dw, float(delta)))
        changed.add(i)
        if len(accepted) >= cap:
            break
    exactP = features(rec(words.reshape(-1, M) / 64, edges), p, q, scale).reshape(
        P.shape
    )
    # Rebuild from integer words and PSD factors, not the incremental candidate cache.
    AY = getY(exactP, W).reshape(-1, D)
    final = float(np.linalg.norm(AY.T @ AY - target))
    predicted = old**2 + sum(a[-1] for a in accepted)
    if abs(final**2 - predicted) > 1e-10 or np.max(np.abs(P - exactP)) > 1e-12:
        raise ValueError("exact delta or words check failed")
    return {
        "pre": old,
        "after": final,
        "scanned_rows": len(rows),
        "proposals": len(choices),
        "tested": tried,
        "accepted": accepted,
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verifier", type=Path, required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--channels", type=int, default=44)
    a.add_argument("--sweeps", type=int, default=60)
    a.add_argument("--rounds", type=int, default=6)
    a.add_argument("--rows", type=int, default=180)
    a.add_argument("--cap", type=int, default=24)
    a.add_argument(
        "--log-moves",
        action="store_true",
        help="include accepted address/angle edits in the receipt",
    )
    a.add_argument("--seed", type=int, default=231)
    a.add_argument("--scratch", type=Path)
    opt = a.parse_args()
    sys.path.insert(0, str(opt.verifier.resolve().parent))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as rec
    from dfthcsos.verify import load_inputs

    data = load_inputs(opt.input)
    n = data.num_orbitals
    r, b, oc = data.w.shape
    c = opt.channels
    assert (n, r, b, oc) == (76, 9, 127, 45) and 1 <= c <= oc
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
    ev = np.linalg.eigvalsh(E)
    # Any PSD total rank <= R*C leaves this eigenvalue tail.
    pos = np.sort(np.maximum(ev, 0))[::-1]
    floor = float(np.sqrt((pos[r * c :] ** 2).sum() + (np.minimum(ev, 0) ** 2).sum()))
    result = {
        "shape": [r, b, c],
        "positive_rank_floor_ha": floor,
        "threshold_ha": 0.020,
        "seed": opt.seed,
        "precision_bits": 7,
        "rounds": [],
    }
    if floor > 0.020:
        result["skip"] = "positive rank screen"
        opt.out.write_text(json.dumps(result, indent=2) + "\n")
        return
    with np.load(opt.input, allow_pickle=False) as f:
        words = f["angle_words"][n:].reshape(r, b, n - 1).copy()
        edges = f["tree_edges"].copy()
    P = features(rec(words.reshape(-1, n - 1) / 64, edges), p, q, scale).reshape(
        r, b, -1
    )
    W = data.w.copy()
    rng = np.random.default_rng(opt.seed)
    original = words.copy()
    for t in range(opt.rounds):
        W = fit(P, E, W, c, opt.sweeps if t == 0 else max(5, opt.sweeps // 4))
        rows = rng.choice(r * b, min(r * b, opt.rows), replace=False)
        row = discrete(P, W, words, edges, E, p, q, scale, rows, opt.cap, rec)
        if not opt.log_moves:
            row["accepted_count"] = len(row.pop("accepted"))
        row["iteration"] = t
        row["changed_words"] = int(np.sum(words != original))
        result["rounds"].append(row)
        print({k: v if k != "accepted" else len(v) for k, v in row.items()}, flush=True)
        opt.out.write_text(json.dumps(result, indent=2) + "\n")
        if opt.scratch:
            np.savez(opt.scratch, words=words, weights=W)
        if row["after"] < 0.01999:
            break


if __name__ == "__main__":
    main()
