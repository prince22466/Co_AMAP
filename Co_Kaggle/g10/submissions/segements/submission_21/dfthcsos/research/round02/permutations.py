"""Reorder physically interchangeable FeMoCo basis rows and test exact compiler costs."""

import argparse, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def rows_to_int(bits):
    return [int.from_bytes(b.tobytes(), "big") for b in np.packbits(bits, axis=-1)]


def rank(rows):
    echelon = {}
    for value in rows:
        while value and value.bit_length() in echelon:
            value ^= echelon[value.bit_length()]
        if value:
            echelon[value.bit_length()] = value
    return len(echelon)


def count(one, low=4):
    a, j = one.shape
    n = (a - 1).bit_length()
    l = 1 << low
    h = (a + l - 1) // l
    rows = ((one[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(a, -1)
    tab = np.zeros((1 << n, rows.shape[-1]), np.uint8)
    tab[:a] = rows
    for i in range(a, h * l):
        tab[i] = rows[h * l - l] ^ rows[i % l] ^ rows[0]
    for b in range(n):
        tmp = tab.reshape(-1, 2, 1 << b, rows.shape[-1])
        tmp[:, 1] ^= tmp[:, 0]
    f = tab.reshape(-1, l, rows.shape[-1])[1:h, 1:, :].copy()
    keep = []
    piv = {}
    for col, val in enumerate(rows_to_int(f.reshape(-1, rows.shape[-1]).T)):
        while val and val.bit_length() in piv:
            val ^= piv[val.bit_length()]
        if val:
            piv[val.bit_length()] = val
            keep.append(col)
    prep = (l - 1 - low) + (h - 1 - (n - low))
    bits = np.packbits(f.transpose(2, 1, 0), axis=-1)
    return prep + sum(
        (rank([int.from_bytes(b.tobytes(), "big") for b in bits[k]]) + 1) // 2
        for k in keep
    )


def make_permutation(key, groups, b, n, modulus, mode):
    indexes = np.arange(n + groups * b)
    for r in range(groups):
        block = np.arange(n + r * b, n + (r + 1) * b)
        for k in range(modulus):
            lane = block[block % modulus == k]
            values = key[lane]
            if mode == "reverse-all" or (mode == "reverse-alternate" and k % 2):
                values = -values
            indexes[lane] = lane[np.argsort(values, kind="stable")]
    return indexes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("output", type=Path)
    o = cli.parse_args()
    o.output.mkdir(exist_ok=True, parents=True)
    with np.load(o.baseline, allow_pickle=False) as data:
        z = dict(data)
    a = z["angle_words"]
    w = z["W"]
    n = len(z["tree_edges"]) + 1
    r, b, c = w.shape
    vec = reconstruct_u_vectors(a / 64.0, z["tree_edges"])
    rng = np.random.default_rng(515)
    k0 = np.argmax(np.abs(vec), axis=1)
    unit = vec * np.where(vec[np.arange(len(vec)), k0] < 0, -1.0, 1.0)[:, None]
    _, _, eig = np.linalg.svd(unit[n:], full_matrices=False)
    keys = {
        "original": np.arange(len(a)),
        "dominant": k0 + 0.001 * np.max(np.abs(vec), axis=1),
    }
    keys |= {f"pc{j}": unit @ eig[j] for j in range(6)}
    keys |= {f"rp{j}": unit @ rng.normal(size=n) for j in range(6)}
    data = []
    best = (float("inf"), None, None)
    for name, key in keys.items():
        modes = ("same",) if name == "original" else ("same", "reverse-alternate")
        for mode in modes:
            perm = make_permutation(key, r, b, n, 16, mode)
            assert np.array_equal(perm % 16, np.arange(len(a)) % 16)
            assert len(np.unique(perm)) == len(a)
            counts = [count(d) for d in batch_deltas(a[perm], 5)]
            total = sum(counts)
            data.append(
                {"ordering": name, "mode": mode, "lookup_toffolis_per_pass": total}
            )
            print(name, mode, total, flush=True)
            if total < best[0]:
                best = total, (name, mode), perm
    assert data[0]["lookup_toffolis_per_pass"] == 4280
    (o.output / "permutation-study.json").write_text(json.dumps(data, indent=2))
    t, name, perm = best
    idx = (perm[n:].reshape(r, b) - n) % b
    ru = np.arange(r)[:, None]
    np.savez(
        o.output / "submission.npz",
        **{**z, "angle_words": a[perm], "W": z["W"][ru, idx], "U": z["U"][ru, idx]},
    )
    print("best", t, name)


if __name__ == "__main__":
    main()
