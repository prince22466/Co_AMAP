"""Optimistic resource screen and grouped PSD fits for FeMoCo small-B layouts."""

from pathlib import Path
import argparse, json, sys
import numpy as np
from dfthcsos.verify import load_inputs, heuristic_costs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round01"))
from chemistry_study import fit_channel_covariances, packed_pair_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with np.load(a.input, allow_pickle=False) as z:
        f = dict(z)
    data = load_inputs(a.input)
    n = data.num_orbitals
    u = reconstruct_u_vectors(f["angle_words"] / 64.0, f["tree_edges"])[n:]
    i, j = np.tril_indices(n)
    scale = np.where(i == j, 1.0, np.sqrt(2.0))
    P = packed_pair_rows(u, i, j, scale).reshape(9, 127, -1)
    target = (
        data.ref["tei"][i[:, None], j[:, None], i[None, :], j[None, :]].astype(
            "float64"
        )
        * scale[:, None]
        * scale[None, :]
    )
    ident = (i == j).astype(float)
    sym = data.S[i, j] * scale
    target += 0.5 * (np.outer(ident, sym) + np.outer(sym, ident))
    results = {"resources": [], "fits": []}
    for r, b, c in [
        (9, 127, 45),
        (12, 95, 34),
        (15, 76, 27),
        (18, 63, 23),
        (24, 47, 18),
        (30, 38, 14),
        (36, 31, 12),
        (44, 25, 10),
        (57, 20, 8),
        (72, 16, 6),
        (90, 13, 5),
        (100, 12, 4),
    ]:
        h = heuristic_costs(76, r, b, c, 7)
        q = h["qubits"] + 35
        lam = 46.86209255305696
        base = 3355599588.3155375
        results["resources"].append(
            {
                "shape": [r, b, c],
                "scored_qubits": q,
                "heuristic_toffolis": h["toffoli"],
                "allowed_angle_toffolis_per_pass_at_15x": float(
                    (base / 15 / (lam * q) - h["toffoli"]) / 2
                ),
                "speedup_if_lambda_and_angle_cost_unchanged": float(
                    base / (lam * q * (h["toffoli"] + 8560))
                ),
            }
        )
    for order in ["original", "weight-pc", "orbital-pc"]:
        blocks = []
        for r in range(9):
            labels = np.arange(127)
            orb = u.reshape(9, 127, -1)[r]
            if order == "weight-pc":
                w = data.w[r]
                left, _, _ = np.linalg.svd(w, full_matrices=False)
                labels = np.argsort(left[:, 0])
            if order == "orbital-pc":
                left, _, _ = np.linalg.svd(P[r], full_matrices=False)
                labels = np.argsort(left[:, 0])
            rows = P[r, labels]
            w = data.w[r, labels]
            complete = np.vstack([rows, P[(r + 1) % 9, 0]])
            blocks.append(complete.reshape(8, 16, -1))
        dictionary = np.concatenate(blocks)
        # Fit from an all-zero initialization; here even the more permissive C=B case is tested.
        for channels in [16, 6]:
            err, _ = fit_channel_covariances(
                dictionary, target, np.zeros((72, 16, 16)), channels, 12
            )
            row = {
                "ordering": order,
                "shape": [72, 16, channels],
                "two_body_error_Ha": err,
                "sweeps": 12,
            }
            results["fits"].append(row)
            print(row, flush=True)
    a.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
