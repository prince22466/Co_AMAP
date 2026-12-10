"""Estimate the score leverage of a hypothetical record followed by border lifts and deletions."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import SIZES, grid_side


def hypothetical_gains(n, length, baseline):
    k = math.floor(length)
    best = baseline.copy()
    for layers in range(math.ceil(baseline.max() - length)):
        count = n + layers * (2 * k + layers)
        best[:count] = np.minimum(best[:count], length + layers)
    return (baseline - best) / np.sqrt(np.arange(1, len(best) + 1))


def report(args):
    reference, sides, _ = load_reference(args.baseline, args.report, args.sides)
    baseline = np.array([float(sides[n]) if sides[n] is not None else grid_side(n) for n in SIZES])
    with args.targets.open(encoding="utf-8-sig", newline="") as handle:
        potential = {int(r["n"]): float(r["record_side"]) for r in csv.DictReader(handle)}
    roots = [n for n in SIZES if baseline[n - 1] - potential[n] > 1e-7]
    gains = np.array([hypothetical_gains(n, potential[n], baseline) for n in roots]).reshape(-1, len(baseline))
    accumulated = np.zeros(len(baseline))
    remaining = gains.copy()
    ranking = []
    base_score = float(reference["official_metric_score"])
    while len(roots):
        incremental = np.maximum(remaining - accumulated, 0).sum(axis=1)
        index = int(incremental.argmax())
        if incremental[index] < 1e-10:
            break
        n = roots[index]
        accumulated = np.maximum(accumulated, gains[index])
        remaining[index] = 0
        ranking.append((n, potential[n], gains[index][n - 1], gains[index].sum(),
                        int(np.count_nonzero(gains[index] > 1e-9)), incremental[index], base_score - accumulated.sum()))

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "record_side", "direct_gain", "gain_with_lifts_and_deletions", "sizes_affected",
                         "marginal_gain", "hypothetical_score"))
        writer.writerows(ranking)
    count = next((i for i, row in enumerate(ranking, 1) if row[-1] < args.goal), None)
    print(f"{len(roots)} shorter reported sides, {len(ranking)} ranked by incremental score gain")
    print(f"Hypothetical score after all roots {base_score - accumulated.sum():.12f}")
    print(f"Greedy roots to hypothetical score below {args.goal:g}: {count}")
    for n, length, direct, total, affected, _, _ in ranking[:10]:
        print(f"n={n} side={length:.8f} direct={direct:.8f} propagated={total:.8f} sizes={affected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--goal", type=float, default=22.05)
    report(parser.parse_args())
