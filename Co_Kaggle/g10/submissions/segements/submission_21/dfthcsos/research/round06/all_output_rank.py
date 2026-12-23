"""Exhaustive exact GF(2) certificate for the native 4/7 address cut.

For each nonzero low vector u, evaluate the tall matrix whose j-th column is
M_j @ u, with M_j the selected interaction basis direction. If that matrix
has full column rank, no nonzero output combination is killed by that u.
Checking all u thus proves every nonzero output direction is full low rank.
This certifies one compiler's output-basis limitation and nothing broader.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

from rebatch_envelope import buildtab
from shared_rank_probe import live


def rank_or_witness(columns):
    piv = {}
    for j, c in enumerate(columns):
        f = 1 << j
        while c:
            t = c.bit_length()
            if t not in piv:
                piv[t] = (c, f)
                break
            v, g = piv[t]
            c ^= v
            f ^= g
        else:
            return f
    return 0


def check(M):
    H, L, d = M.shape
    row = []
    for j in range(L):
        row.append(
            [
                int.from_bytes(p.tobytes(), "little")
                for p in np.packbits(M[:, j, :].T, axis=1, bitorder="little")
            ]
        )
    v = [0] * d
    count = 0
    witnesses = set()
    for i in range(1, 1 << L):
        idx = (i & -i).bit_length() - 1
        v = [a ^ b for a, b in zip(v, row[idx], strict=True)]
        w = rank_or_witness(v)
        if w:
            count += 1
            witnesses.add(w)
    return {
        "high_rows": H,
        "low_rows": L,
        "basis_dim": d,
        "checked_nonzero_low_vectors": (1 << L) - 1,
        "singular_low_vectors": count,
        "example_output_null_directions": sorted(witnesses)[:20],
        "every_nonzero_output_direction_full_low_rank": count == 0,
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    o = a.parse_args()
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
    ds = batch_deltas(angles, 5)
    print(
        json.dumps(
            {i: check(live(buildtab(d, 4, 7)[1:, 1:])) for i, d in enumerate(ds)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
