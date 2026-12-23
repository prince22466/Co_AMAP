"""Freeze all words for an equal-sweep PSD control, then cost exact compiler outputs without a score claim."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from lattice import features, fit, getY


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verifier", type=Path, required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--scratch", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--research", type=Path, required=True)
    a.add_argument("--sweeps", type=int, required=True)
    args = a.parse_args()
    sys.path.insert(0, str(args.verifier.resolve().parent))
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as rec
    from dfthcsos.verify import load_inputs

    data = load_inputs(args.input)
    n = data.num_orbitals
    r, b, _ = data.w.shape
    p, q = np.tril_indices(n)
    scale = np.where(p == q, 1.0, np.sqrt(2))
    D = len(p)
    E = (
        data.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]]
        * scale[:, None]
        * scale[None, :]
    )
    I = (p == q).astype(float)
    S = data.S[p, q] * scale
    E += 0.5 * (np.outer(I, S) + np.outer(S, I))
    d = np.load(args.input, allow_pickle=False)
    s = np.load(args.scratch, allow_pickle=False)
    c = s["weights"].shape[-1]
    edges = d["tree_edges"]
    words = d["angle_words"]

    def FF(ww):
        return features(rec(ww[n:] / 64, edges), p, q, scale).reshape(r, b, -1)

    P = FF(words)
    W = fit(P, E, data.w, c, args.sweeps)
    yy = getY(P, W).reshape(-1, D)
    frozen = float(np.linalg.norm(yy.T @ yy - E))
    modified = words.copy()
    modified[n:] = s["words"].reshape(-1, n - 1)
    p2 = FF(modified)
    yy = getY(p2, s["weights"]).reshape(-1, D)
    actual = float(np.linalg.norm(yy.T @ yy - E))
    comp = load(args.research / "round01" / "compile_xor.py", "indep_compiler")
    results = {}
    for name, ww in [("before", words), ("after", modified)]:
        counts = []
        for delta in batch_deltas(ww, 5):
            cir = comp.build(delta)
            counts.append(int(cir.operation_statistics().num_toffoli_like))
        results[name] = counts
    # Count constructive distinct-address patches, upper bounds only, not compiled here.
    sparse_rows = [
        int(np.count_nonzero(np.any(x != y, axis=1)))
        for x, y in zip(batch_deltas(words, 5), batch_deltas(modified, 5))
    ]
    out = {
        "achieved_e2_ha": actual,
        "fixed_word_matched_sweeps": args.sweeps,
        "fixed_word_matched_e2_ha": frozen,
        "edited_angle_word_count": int(np.sum(modified != words)),
        "affected_delta_addresses_per_lane": sparse_rows,
        "quotient_compiler_toffoli_per_lane": results,
        "quotient_per_pass": {k: sum(v) for k, v in results.items()},
        "known_best_exact_unmodified_per_pass": 3556,
        "conditional_lookup_budget_to_match_R04_at_unchanged_lambda": 3596.5,
        "scope": "Resource counts for emitted quotient circuits, not an official score. Other compilers may be cheaper; the R04 circuits cannot be used unchanged for edited tables.",
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
