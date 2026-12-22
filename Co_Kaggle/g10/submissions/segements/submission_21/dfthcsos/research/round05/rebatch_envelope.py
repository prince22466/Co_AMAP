"""Mechanically cost re-batching the exact FeMoCo lookup with the pruned ANF compiler.

It only screens the finite family of splits supported by compile_xor.py and
does not bound different compilers. The chemistry table/factorization and
its angle precision are fixed. Every reported bound uses official scoring.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import heuristic_costs


def rankrows(a):
    rows = np.packbits(a, axis=1)
    piv = {}
    for v in rows:
        n = int.from_bytes(v.tobytes(), "big")
        while n:
            d = n.bit_length()
            if d not in piv:
                piv[d] = n
                break
            n ^= piv[d]
    return len(piv)


def buildtab(d, low, brot):
    n = (len(d) - 1).bit_length()
    L = 1 << low
    H = math.ceil(len(d) / L)
    m = d.shape[1] * brot
    t = np.zeros((1 << n, m), np.uint8)
    t[: len(d)] = (
        ((d[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8).reshape(len(d), -1)
    )
    for i in range(len(d), H * L):
        t[i] = t[H * L - L] ^ t[i % L] ^ t[0]
    for b in range(n):
        v = t.reshape(-1, 2, 1 << b, m)
        v[:, 1] ^= v[:, 0]
    return t.reshape(-1, L, m)[:H]


def plan(d, low, brot):
    n = (len(d) - 1).bit_length()
    n - low
    L = 1 << low
    H = math.ceil(len(d) / L)
    # Highest allocated address bit can be unused in a partial stripe; count bits present.
    precomp = (L - 1 - low) + (H - 1 - (H - 1).bit_length())
    raw = buildtab(d, low, brot)[1:, 1:]
    piv = {}
    chosen = []
    for i in range(raw.shape[2]):
        n = int.from_bytes(np.packbits(raw[:, :, i].ravel()).tobytes(), "big")
        while n:
            d = n.bit_length()
            if d not in piv:
                piv[d] = n
                chosen.append(i)
                break
            n ^= piv[d]
    ranks = [rankrows(raw[:, :, i].T) for i in chosen]
    return {
        "precomp": precomp,
        "active": len(chosen),
        "direct": sum(math.ceil(r / 2) for r in ranks),
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    a.add_argument("--baseline-receipt", required=True, type=Path)
    a.add_argument("--reference-receipt", required=True, type=Path)
    a.add_argument("--target", type=float, default=15.0)
    o = a.parse_args()
    base = json.loads(o.baseline_receipt.read_text())
    lam = base["lambda_eff"]
    ref = json.loads(o.reference_receipt.read_text())["score"]
    p = base["brot"]
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
        R, B, C = z["W"].shape
    he = heuristic_costs(angles.shape[1] + 1, R, B, C, p)
    n = (angles.shape[0] - 1).bit_length()
    result = {
        "target": o.target,
        "ref_cost": ref,
        "reference_lambda": lam,
        "n": n,
        "brot": p,
        "heuristic": he,
        "cases": [],
    }
    for J in range(1, (128 - n) // p + 1):
        deltas = batch_deltas(angles, J)
        w = 128 - n - J * p
        Q = he["qubits"] + J * p
        limit = math.floor((ref / o.target / (lam * Q) - he["toffoli"]) / 2)
        case = {
            "J": J,
            "K": len(deltas),
            "Q": Q,
            "ancillas": w,
            "lookup_budget": limit,
            "mean_per_lane": limit / len(deltas),
            "splits": [],
        }
        for l in range(1, n):
            L = 1 << l
            H = math.ceil(len(angles) / L)
            precomp = (L - 1 - l) + (H - 1 - (H - 1).bit_length())
            aw = precomp + 2
            if aw > w:
                continue
            pp = [plan(d, l, p) for d in deltas]
            T = sum(x["precomp"] + x["direct"] for x in pp)
            cost = lam * Q * (he["toffoli"] + 2 * T)
            case["splits"].append(
                {
                    "l": l,
                    "work": aw,
                    "lookup_toffoli_per_pass": T,
                    "score": cost,
                    "ratio": ref / cost,
                    "details": pp,
                }
            )
        result["cases"].append(case)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
