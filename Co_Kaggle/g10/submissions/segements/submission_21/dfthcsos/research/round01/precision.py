"""Finite-grid FeMoCo angle precision screen. Read-only S21, no verifier modifications."""

from pathlib import Path
import numpy as np, json, os, sys, argparse
from dfthcsos.verify import load_inputs, evaluate_words, heuristic_costs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

arg = argparse.ArgumentParser(description=__doc__)
arg.add_argument("--candidate", type=Path, required=True, help="FeMoCo DFTHC directory")
arg.add_argument("--out", type=Path, required=True)
args = arg.parse_args()
S = args.candidate / "submission.npz"
z = np.load(S)
inp = load_inputs(S)
A = z["angle_words"]
G = z["tree_edges"]
U = reconstruct_u_vectors(A / 64.0, G)
J = 5
ref = 3355599588.3155365


def quantize(U, G, b):
    # Reverse the actual Givens order, retaining the optimal attainable
    # subspace projection for every subtree instead of adding independent
    # per-angle rounding errors. Negative signs propagate into edge angles.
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


def balanced_edges(n, perm):
    out = []

    def f(indices):
        if len(indices) < 2:
            return
        m = (len(indices) + 1) // 2
        out.append((indices[0], indices[m]))
        f(indices[:m])
        f(indices[m:])

    f(perm)
    return np.array(out)


D = [
    ("stock", G),
    ("star", np.array([(0, c) for c in range(1, 76)])),
    ("balanced", balanced_edges(76, list(range(76)))),
]
rng = np.random.default_rng(20261222)
modes = [
    ("base7", G, A, 7),
    ("round6", G, np.rint(A / 2).astype(int) % 64, 6),
    ("floor6", G, A // 2, 6),
]
for name, edges in D:
    for b in [6, 5]:
        modes.append((name + str(b), edges, quantize(U, edges, b), b))
results = []
for name, edges, words, b in modes:
    C = heuristic_costs(76, 9, 127, 45, b)
    uq = reconstruct_u_vectors(words / (2 ** (b - 1)), edges)
    mm = evaluate_words(inp, words, edges, b)
    res = {
        "case": name,
        "brot": b,
        "mean_abs_vector_overlap": float(abs((uq * U).sum(1)).mean()),
        "error_1": mm["error_1"],
        "error_2": mm["error_2"],
        "gap": mm["E_gap"],
        "lambda_eff": mm["lambda_eff"],
        "heuristic_t": C["toffoli"],
        "qubits_at_J5": C["qubits"] + J * b,
    }
    print(json.dumps(res), flush=True)
    results.append(res)
args.out.write_text(json.dumps(results, indent=2))
