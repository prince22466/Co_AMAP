"""Enumerate noncontiguous exact low/high cuts for the fixed FeMoCo deltas."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

from rebatch_envelope import rankrows
from shared_rank_probe import live


def cut(bits, k, total):
    L = 1 << len(k)
    a = np.arange(1 << bits)
    p = tuple(k) + tuple(t for t in range(bits) if t not in k)
    x = sum(((a >> i) & 1) << h for i, h in enumerate(p)).reshape(-1, L)
    H = int(np.count_nonzero(x[:, 0] < total))
    assert np.array_equal(x[:H, 0] < total, np.ones(H, dtype=bool))
    assert np.all(x[H:, 0] >= total)
    w = (L - 1 - len(k)) + (H - 1 - (H - 1).bit_length())
    return L, H, w, x[:H].ravel()


def count(d, L, H, x):
    bits = ((d[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(len(d), -1)
    f = np.zeros((1 << (len(x) - 1).bit_length(), bits.shape[1]), np.uint8)
    valid = x < len(d)
    f[: len(x)][valid] = bits[x[valid]]
    for i in np.flatnonzero(~valid):
        if x[i % L] < len(d):
            f[i] = f[(i // L) * L] ^ f[i % L] ^ f[0]
        else:
            f[i] = f[(i // L) * L]
    for b in range((len(x) - 1).bit_length()):
        v = f.reshape(-1, 2, 1 << b, f.shape[1])
        v[:, 1] ^= v[:, 0]
    m = live(f.reshape(-1, L, f.shape[1])[1:H, 1:])
    return sum((rankrows(m[:, :, j].T) + 1) // 2 for j in range(m.shape[2]))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    o = a.parse_args()
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
    ds = batch_deltas(angles, 5)
    b = (len(angles) - 1).bit_length()
    best = []
    for n in range(1, b):
        for k in combinations(range(b), n):
            L, H, w, x = cut(b, k, len(angles))
            if w + 2 > 82:
                continue
            cnt = [w + count(d, L, H, x) for d in ds]
            best.append(
                {
                    "low": k,
                    "high_patterns": H,
                    "work": w + 2,
                    "per_lane": cnt,
                    "per_pass": sum(cnt),
                }
            )
    out = {
        "cuts_tested": len(best),
        "best": sorted(best, key=lambda z: z["per_pass"])[:20],
        "oracle_best_per_lane": [
            min(p["per_lane"][k] for p in best) for k in range(len(ds))
        ],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
