"""Fit the missing square in a near miss before whole-layout refinement."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import HEADER, groups, write_rows
from autoresearch.common.polish import decimal_rows, half_extent
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import recenter


def refine_insertion(pose, seed, length):
    adjacent = pose[np.linalg.norm(pose[:, :2] - seed[:2], axis=1) < 2.1]
    x, y, angle = adjacent.T
    c, s = np.cos(angle), np.sin(angle)

    def loss(square):
        xc, yc, theta = square
        dx, dy = xc - x, yc - y
        cos, sin = np.cos(theta), np.sin(theta)
        on_fixed = np.maximum(np.abs(dx * c + dy * s), np.abs(-dx * s + dy * c))
        on_new = np.maximum(np.abs(dx * cos + dy * sin), np.abs(-dx * sin + dy * cos))
        overlap = np.maximum(0, 0.5 + half_extent(theta - angle) - np.maximum(on_fixed, on_new))
        half = half_extent(theta)
        wall = np.maximum(0, np.array([half - xc, half - yc, xc + half - length, yc + half - length]))
        return float(overlap @ overlap + wall @ wall)

    limits = [(float(v - d), float(v + d)) for v, d in zip(seed, (0.25, 0.25, 0.24), strict=True)]
    fitted = minimize(loss, seed, method="Powell", bounds=limits, options={"maxfev": 360})
    return (float(fitted.fun), fitted.x) if fitted.fun <= loss(seed) else (loss(seed), seed)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with args.targets.open(encoding="utf-8-sig", newline="") as handle:
        targets = {int(r['n']): float(r['L']) for r in csv.DictReader(handle)}
    with (args.output / "placements.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "file", "coarse_loss", "refined_loss", "x", "y", "angle"))
        for m, rows in groups(args.seeds):
            n = m + 1
            length = targets[n]
            pose = recenter(np.asarray(rows, dtype=float), length)
            proposals = []
            for coarse, start in insertions(pose, length, 18):
                loss, tile = refine_insertion(pose, start[-1], length)
                proposals.append((loss, coarse, tile))
            chosen = []
            for loss, coarse, tile in sorted(proposals, key=lambda x: x[0]):
                if any(np.linalg.norm(tile[:2] - old[:2]) < 0.4 for old in chosen):
                    continue
                name = f"n{n}_{len(chosen)}.csv"
                packing = np.vstack((pose, tile))
                with (args.output / name).open("w", encoding="utf-8", newline="") as out:
                    coordinates = csv.writer(out, lineterminator="\n")
                    coordinates.writerow(HEADER)
                    write_rows(coordinates, n, decimal_rows(packing))
                writer.writerow((n, name, coarse, loss, *tile))
                chosen.append(tile)
                if len(chosen) == args.count:
                    break
            print(f"n={n} exported {len(chosen)} insertion starts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    run(parser.parse_args())
