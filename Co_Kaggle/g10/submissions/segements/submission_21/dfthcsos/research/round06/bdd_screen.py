"""Finite FeMoCo test: opportunistically share exact output functions across a decision DAG."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def planes(n):
    a = np.arange(1 << n)
    return [
        int.from_bytes(np.packbits((a >> j) & 1, bitorder="little").tobytes(), "little")
        for j in range(n)
    ]


def complement(f, m):
    return min(f, f ^ m)


def reduce_linear(fs, n, use_addresses=True):
    piv = {}

    def add(f):
        while f:
            p = f.bit_length()
            if p not in piv:
                piv[p] = f
                return True
            f ^= piv[p]
        return False

    for f in [(1 << (1 << n)) - 1, *(planes(n) if use_addresses else [])]:
        add(f)
    return [f for f in fs if add(f)]


def pack(x):
    return [
        int.from_bytes(row.tobytes(), "little")
        for row in np.packbits(x.T, axis=1, bitorder="little")
    ]


def padded(d, bits, mode):
    A = len(d)
    N = 1 << bits
    u = ((d[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(A, -1)
    f = np.zeros((N, u.shape[1]), np.uint8)
    f[:A] = u
    if mode == "prefix":
        for i in range(A, N):
            f[i] = f[i ^ 1024]  # Match corresponding suffix in lower half.
    if mode == "stripe":
        L = 16
        for i in range(A, N):
            f[i] = f[((i // L) * L) % 1200] ^ f[i % L] ^ f[0]
    return f


def count_graph(rows, order, davio):
    n = len(order)
    idx = sum(((np.arange(1 << n) >> i) & 1) << p for i, p in enumerate(order))
    fs = reduce_linear(pack(rows[idx]), n)
    by_level = []
    for h in range(n, 0, -1):
        m = (1 << (1 << (h - 1))) - 1
        p0, p1, pd = set(), set(), set()
        for f in fs:
            a, b = f & m, f >> (1 << (h - 1))
            d = a ^ b
            if d in (0, m):
                p0.add(complement(a, m))
                continue
            # One possible product x*d, modulo constant and affine
            # x contributions, shared across every output and branch. We
            # count by function identity even if a real Shannon gate needs
            # more live children, so this is deliberately optimistic.
            dd = complement(d, m)
            pd.add(dd)
            p0.add(complement(a, m))
            p1.add(complement(b, m))
        # Multiplication by a common address bit is XOR-linear. Generate
        # only a GF(2) basis of selector differences modulo the constant.
        # Each basis element then needs one AND at this variable.
        by_level.append(len(reduce_linear(sorted(pd), h - 1, use_addresses=False)))
        if davio:
            nextf = p0.union(pd)
        else:
            nextf = p0.union(p1)
        fs = reduce_linear(sorted(nextf), h - 1)
    return by_level


def score(d, tries, seed):
    n = (len(d) - 1).bit_length()
    rng = random.Random(seed)
    best = {}
    modes = [
        (pad, method)
        for pad in ("zero", "prefix", "stripe")
        for method in ("shannon", "davio")
    ]
    for pad, method in modes:
        u = padded(d, n, pad)
        orders = [list(range(n)), list(reversed(range(n)))]
        for _ in range(tries):
            orders.append(rng.sample(range(n), n))
        stats = []
        # Retain short deterministic coordinate search once a good order is found.
        for o in orders:
            q = count_graph(u, o, method == "davio")
            stats.append((sum(q), o, q))
        curr = min(stats)
        start = curr
        for _ in range(2):
            explore = []
            for i in range(n - 1):
                for j in range(i + 1, n):
                    o = curr[1].copy()
                    o[i], o[j] = o[j], o[i]
                    q = count_graph(u, o, method == "davio")
                    explore.append((sum(q), o, q))
            nex = min(explore)
            if nex[0] >= curr[0]:
                break
            curr = nex
        best[f"{pad}-{method}"] = {
            "optimistic_ands": curr[0],
            "order": curr[1],
            "by_level": curr[2],
            "random_init": start[0],
            "workspace_all_lower_products": sum(curr[2][1:]) + 2,
        }
    return best


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    a.add_argument("--seed", type=int, default=221083)
    a.add_argument("--tries", type=int, default=16)
    a.add_argument("--lane", type=int, action="append")
    o = a.parse_args()
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
    ds = batch_deltas(angles, 5)
    results = {}
    for k in o.lane or range(len(ds)):
        methods = score(ds[k], o.tries, o.seed + k)
        name, result = min(methods.items(), key=lambda x: x[1]["optimistic_ands"])
        results[k] = {"best_method": name, "best": result, "all": methods}
    print(
        json.dumps(
            {
                "lanes": results,
                "seed": o.seed,
                "random_orders_per_method": o.tries,
                "optimistic_ands_per_pass": sum(
                    d["best"]["optimistic_ands"] for d in results.values()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
