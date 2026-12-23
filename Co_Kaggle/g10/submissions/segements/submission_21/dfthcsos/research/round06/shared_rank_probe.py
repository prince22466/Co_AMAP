"""Probe whether output-basis changes yield cheap low/high FeMoCo interactions."""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

from rebatch_envelope import buildtab


def xorrows(cols):
    piv = {}
    for col in cols:
        while col:
            b = col.bit_length()
            if b not in piv:
                piv[b] = col
                break
            col ^= piv[b]
    return len(piv)


def live(rows):
    piv = {}
    out = []
    for j in range(rows.shape[2]):
        a = int.from_bytes(np.packbits(rows[:, :, j].ravel()).tobytes(), "big")
        while a:
            b = a.bit_length()
            if b not in piv:
                piv[b] = a
                out.append(j)
                break
            a ^= piv[b]
    return rows[:, :, out]


def screen(rows, nrandom, seed):
    U = live(rows)
    H, L, d = map(int, U.shape)
    # Convert rows to binary integers for deterministic rank elimination.
    vv = [
        tuple(
            int.from_bytes(m.tobytes(), "big")
            for m in np.packbits(U[:, :, j].T, axis=1)
        )
        for j in range(d)
    ]
    rank0 = [xorrows(v) for v in vv]
    base = sum((r + 1) // 2 for r in rank0)
    if d == 0:
        return
    rng = random.Random(seed)
    ms = {1 << i for i in range(d)}
    for t in (2, 3):
        ms.update(sum(1 << j for j in co) for co in combinations(range(d), t))
    ms.update(rng.getrandbits(d) for _ in range(nrandom))
    ms.discard(0)
    cand = []
    for mask in sorted(ms):
        A = [0] * L
        s = mask
        while s:
            j = (s & -s).bit_length() - 1
            A = [p ^ q for p, q in zip(A, vv[j], strict=True)]
            s &= s - 1
        rk = xorrows(A)
        cand.append(((rk + 1) // 2, mask, rk))
    P = {}
    basis = []
    for cost, b, rk in sorted(cand):
        m = b
        while m:
            t = m.bit_length()
            if t not in P:
                P[t] = m
                basis.append((cost, b, rk))
                break
            m ^= P[t]
    assert len(basis) == d
    return {
        "width": d,
        "candidates": len(ms),
        "base_mixed": base,
        "optimized_mixed": sum(o[0] for o in basis),
        "rank_set": sorted({c[2] for c in cand}),
        "basis_ranks": [c[2] for c in basis],
        "precomp_full": (L - L.bit_length()) + (H - H.bit_length()),
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    a.add_argument("--seed", type=int, default=221083)
    a.add_argument("--nrandom", type=int, default=2000)
    o = a.parse_args()
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
    ds = batch_deltas(angles, 5)
    results = {}
    for l in (4, 5, 6):
        cases = []
        for k, d in enumerate(ds):
            b = screen(buildtab(d, l, 7)[1:, 1:], o.nrandom, o.seed + k)
            cases.append(b)
        results[l] = cases
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
