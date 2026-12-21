"""Optimistic fixed-word relaxed ranks for the organizer FeMoCo Gram.

Allow a single PSD matrix over the union of all packed orbital-pair
directions, permitting forbidden cross-group couplings. Its residual
floor cannot reject geometry outside this fixed word table.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, svd
from quantized_pursuit import read_target


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extension_bound(target, q, threshold=0.020):
    # The component in span(F)^orthogonal must still be fit. If at most m
    # row vectors change, the fitted Gram compressed onto that complement
    # is PSD with rank at most m, independent of the weight factorization.
    complement = target - q.T @ (q @ target)
    complement -= (complement @ q.T) @ q
    spec = eigh(complement, eigvals_only=True, check_finite=False, overwrite_a=True)
    pos = spec[spec > 0][::-1]
    neg2 = float(np.sum(spec[spec < 0] ** 2))
    tails = np.sqrt(np.r_[np.cumsum(pos[::-1] ** 2)[::-1], 0] + neg2)
    feasible = np.flatnonzero(tails <= threshold)
    m = int(feasible[0]) if len(feasible) else None
    return dict(threshold_ha=threshold, untouched_tail_ha=float(tails[0]),
                complement_negative_norm_ha=float(np.sqrt(neg2)),
                necessary_replaced_or_added_rows=m,
                previous_tail_ha=None if not m else float(tails[m-1]),
                at_cutoff_tail_ha=None if m is None else float(tails[m]))


def describe(target, f, w, extension=False):
    c = w.shape[-1]
    stacked = f.reshape(-1, f.shape[-1])
    s, v = svd(stacked, full_matrices=False, check_finite=False)[1:]
    keep = s > s[0] * 2e-10
    q = v[keep]
    eig = eigh((q @ target) @ q.T, eigvals_only=True, check_finite=False)
    positive = eig[eig > 0][::-1]
    norm2 = np.sum(target * target)
    floor = lambda cutoff: float(np.sqrt(max(0., norm2 - sum(positive[:cutoff] ** 2))))
    x = w.transpose(0, 2, 1) @ f
    res = target.copy()
    for z in x:
        res -= z.T @ z
    cap_binding = []
    stored_rank = []
    for fg, z in zip(f, x):
        _, sg, vg = svd(fg, full_matrices=False, check_finite=False)
        qg = vg[sg > max(sg[0] * 2e-10, 1e-14)]
        eg = eigh((qg @ res) @ qg.T + (qg @ z.T) @ (z @ qg.T),
                  eigvals_only=True, check_finite=False)
        cap_binding.append(int(np.count_nonzero(eg > 2e-10)))
        stored_rank.append(int(np.linalg.matrix_rank(z, tol=2e-10)))
    row = dict(shape=list(w.shape), union_rank=int(keep.sum()),
                positive_compressed_modes=len(positive),
                fixed_union_psd_floor_any_rank_ha=floor(len(positive)),
                fixed_union_psd_floor_rank297_ha=floor(297),
                fixed_union_psd_floor_rank324_ha=floor(324),
                direct_e2_ha=float(np.linalg.norm(res)),
                cap_binding_groups=sum(k > c for k in cap_binding),
                local_positive_modes=cap_binding, stored_block_channel_ranks=stored_rank,
                total_stored_channels=sum(stored_rank))
    if extension:
        row["extension_bound"] = extension_bound(target, q)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("archive", nargs="+", type=Path)
    p.add_argument("--extension", action="store_true", help="Also diagonalize the complementary compression.")
    a = p.parse_args()
    target, pair, _ = read_target(a.s14)
    rows = []
    for path in a.archive:
        with np.load(path, allow_pickle=False) as d:
            u, w = d["u"], d["w"]
        row = dict(sha256=sha(path), **describe(target, pair.feature(u), w, a.extension))
        rows.append(row)
        print(json.dumps(row), flush=True)
    a.out.write_text(json.dumps(dict(s14_sha256=sha(a.s14), data=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
