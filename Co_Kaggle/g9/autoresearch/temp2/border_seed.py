"""Remove a loaded square from a promising family and tighten the remaining packing."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import HEADER, write_rows
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans, try_step
from autoresearch.temp2.eject_tile import ejectable
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter


def reduce_layout(n, original, removed, old, target, library):
    tail = recenter(original, target)[list(removed)].copy()
    source = np.delete(original, removed, axis=0)
    best = add_clearance(normalize(source))
    for trust in (0.008, 0.0030, 0.0015):
        best = try_step(normalize(best), trust, release_upright=True)
    pressure = Pressure(library)
    compressed = best.copy()
    for length, iterations in ((old - 0.001, 360), (target - 0.001, 790)):
        compressed = pressure.repair(recenter(compressed, length), length, iterations)
    safe = add_clearance(normalize(compressed))
    if safe is not None and max(spans(safe)) < max(spans(best)):
        best = safe
    shrink = float(max(spans(best)))
    if shrink > target - 3e-7:
        return n, removed, old, target, shrink, None, []

    centered = recenter(best, target)
    proposals = list(tail)
    for _, proposal in insertions(centered, target, 8):
        tile = proposal[-1]
        if all(np.linalg.norm(tile[:2] - prior[:2]) > 1.05 for prior in proposals):
            proposals.append(tile)
            if len(proposals) == 4:
                break
    return n, removed, old, target, shrink, best, proposals


def run(args):
    _, sides, layouts = load_reference(args.baseline, args.report, args.sides)
    args.output.mkdir(parents=True, exist_ok=False)
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "removed_square", "old_side", "test_side", "donor_side", "candidate_centers"))
        jobs = []
        for n in args.sizes:
            original = normalize(np.asarray(layouts[n], dtype=float))
            old = float(sides[n])
            if args.tiles:
                anchors = args.tiles
            else:
                anchors = list(map(int, ejectable(original, max(args.starts, 8) if args.removed == 2 else args.starts)))
            choices = list(combinations(anchors, args.removed))
            if args.removed == 2:
                choices.sort(key=lambda pair: -np.linalg.norm(original[pair[0], :2] - original[pair[1], :2]))
            for removed in choices[:args.starts]:
                jobs.append(pool.submit(reduce_layout, n, original, removed, old, old - args.margin, args.library))
        for result in as_completed(jobs):
            n, removed, old, target, side, pose, sites = result.result()
            removal = '-'.join(map(str, removed))
            writer.writerow((n, removal, old, target, side, len(sites)))
            handle.flush()
            if pose is None:
                continue
            directory = args.output / f"n{n}_{removal}"
            directory.mkdir()
            with (directory / "donor.csv").open("w", encoding="utf-8", newline="") as out:
                coordinates = csv.writer(out, lineterminator="\n")
                coordinates.writerow(HEADER)
                write_rows(coordinates, len(pose), decimal_rows(pose))
            with (directory / "placements.csv").open("w", encoding="utf-8", newline="") as out:
                centers = csv.writer(out, lineterminator="\n")
                centers.writerow(("n", "x", "y", "angle"))
                for site in sites:
                    centers.writerow((n, *site))
            with (directory / "sides.csv").open("w", encoding="utf-8", newline="") as out:
                target_side = csv.writer(out, lineterminator="\n")
                target_side.writerow(("n", "L"))
                target_side.writerow((n, target + 3e-6))
            print(f"n={n} removal {removal} reached {side:.12f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--margin", type=float, default=0.004)
    parser.add_argument("--starts", type=int, default=6)
    parser.add_argument("--removed", type=int, choices=(1, 2), default=1)
    parser.add_argument("--tiles", type=int, nargs="+", help="Zero-based square IDs to consider removing")
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
