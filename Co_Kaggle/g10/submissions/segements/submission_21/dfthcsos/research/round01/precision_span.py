"""Conservative lower bound for ANY W fit at fixed decoded 6-bit orbitals."""

import os, numpy as np, sys, json, argparse
from pathlib import Path
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

arg = argparse.ArgumentParser(description=__doc__)
arg.add_argument("--candidate", type=Path, required=True, help="FeMoCo DFTHC directory")
arg.add_argument("--out", type=Path, required=True)
args = arg.parse_args()
S = args.candidate / "submission.npz"
Z = np.load(S)
inputs = load_inputs(S)
A = Z["angle_words"]
G = Z["tree_edges"]
src = reconstruct_u_vectors(A / 64.0, G)
N = 76
p, q = np.tril_indices(N)
m = np.where(p == q, 1.0, 2**0.5)
H = inputs.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]].astype("float64")
Si = inputs.S[p, q]
I = (p == q).astype(float)
H += 0.5 * (Si[:, None] * I[None, :] + I[:, None] * Si[None, :])
H *= m[:, None] * m[None, :]


def qtree(U, G, b):
    X = U.copy()
    K = 2**b
    Q = np.zeros((len(U), len(G)), int)
    for t, (p, c) in reversed(list(enumerate(G))):
        x = X[:, p].copy()
        y = X[:, c].copy()
        k = np.rint(np.arctan2(y, x) * K / (2 * np.pi)).astype(int)
        Q[:, t] = k % K
        a = k * (2 * np.pi / K)
        X[:, p] = x * np.cos(a) + y * np.sin(a)
    return Q


def balanced(v):
    if len(v) < 2:
        return []
    mid = (len(v) + 1) // 2
    return [(v[0], v[mid])] + balanced(v[:mid]) + balanced(v[mid:])


B = np.array(balanced(list(range(N))))
D = [
    ("baseline", G, A, 7),
    ("floor6", G, A // 2, 6),
    ("original6", G, qtree(src, G, 6), 6),
    ("balanced6", B, qtree(src, B, 6), 6),
]
res = []
for name, e, w, br in D:
    U = reconstruct_u_vectors(w / (2 ** (br - 1)), e)[N:]
    P = ((U[:, p] * U[:, q]) * m).T
    Q, R = np.linalg.qr(P, mode="reduced")
    # QR including any numerically accidental excess rank only weakens the bound
    M = Q.T @ H
    Hq = M @ Q
    floor = np.linalg.norm(H - (Q @ Hq) @ Q.T)
    rec = {
        "case": name,
        "unrestricted_common_pair_span_lower_bound_Ha": float(floor),
        "minimum_abs_qr_diagonal": float(abs(R.diagonal()).min()),
    }
    print(json.dumps(rec), flush=True)
    res.append(rec)
args.out.write_text(json.dumps(res, indent=2))
