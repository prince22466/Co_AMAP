"""Remove a contacting square, settle the rest, then refill a different cavity."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.polish import (
    GAIN_FLOOR, add_clearance, decimal_rows, normalize, pair_geometry, spans, try_step,
)
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter, save_candidates
from autoresearch.temp2.ssh.fq_search import read_pack


def ejectable(pose, count):
    i, j, _, _, _, _, dot, relative, support = pair_geometry(pose, 1.48)
    gap = np.max(np.abs(dot), axis=1) - support
    score = np.zeros(len(pose))
    contact = np.maximum(0, 1 - gap / 0.022) * (0.25 + 0.75 * np.abs(np.sin(2 * relative)))
    np.add.at(score, i, contact)
    np.add.at(score, j, contact)
    picked = []
    for k in np.argsort(-score, kind="stable"):
        if all(np.linalg.norm(pose[k, :2] - pose[m, :2]) > 2.8 for m in picked):
            picked.append(k)
            if len(picked) == count:
                break
    return picked


def try_move(n, source, pose, old, tile, library, count):
    pressure = Pressure(library)
    target = old - 0.0006
    centered = recenter(pose, target)
    vacancy = centered[tile, :2].copy()
    remaining = np.delete(centered, tile, axis=0)
    for length, iterations in ((old + 0.003, 200), (old - 0.022, 520)):
        remaining = pressure.repair(recenter(remaining, length), length, iterations)
    remaining = recenter(remaining, target)
    starts = []
    for energy, seed in insertions(remaining, target, 4 * count):
        distance = float(np.linalg.norm(seed[-1, :2] - vacancy))
        if distance > 0.65:
            starts.append((energy, distance, seed))
            if len(starts) == count:
                break

    outcomes = []
    best_side = old
    best = None
    for index, (energy, distance, pose) in enumerate(starts):
        for length, iterations in ((old + 0.025, 280), (old + 0.004, 380), (target, 860)):
            pose = pressure.repair(recenter(pose, length), length, iterations)
        _, _, overlap = pressure.objective(recenter(pose, target).ravel(), n, target)
        safe = add_clearance(normalize(pose))
        side = float(max(spans(safe))) if safe is not None else math.inf
        if side < old + 0.012:
            for trust in (0.004, 0.0015):
                safe = try_step(normalize(safe), trust, release_upright=True)
            side = float(max(spans(safe)))
        outcomes.append((n, source, tile, index, distance, energy, overlap, side))
        if side < best_side - GAIN_FLOOR:
            best_side, best = side, list(decimal_rows(safe))
    return n, outcomes, best_side, best


def run(args):
    _, sides, layouts = load_reference(args.baseline, args.report, args.sides)
    sources = [(n, "baseline", normalize(np.asarray(layouts[n], dtype=float))) for n in args.sizes]
    for path in args.packs:
        with path.open(encoding="ascii") as handle:
            n = int(handle.readline().split()[0])
        sources.append((n, path.stem, normalize(read_pack(path, n))))
    args.output.mkdir(parents=True, exist_ok=False)
    lengths = {}
    candidates = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "source", "removed_square", "start", "move_distance", "initial_loss",
                         "final_overlap", "side"))
        jobs = [pool.submit(try_move, n, source, pose, float(sides[n]), tile, args.library, args.insertions)
                for n, source, pose in sources for tile in ejectable(pose, args.removals)]
        for result in as_completed(jobs):
            n, outcomes, side, best = result.result()
            writer.writerows(outcomes)
            handle.flush()
            if best is not None and side < lengths.get(n, float(sides[n])):
                lengths[n], candidates[n] = side, best
                save_candidates(args.output / "candidate.csv", candidates)
                print(f"n={n} side {float(sides[n]):.12f} to {side:.12f}", flush=True)
    save_candidates(args.output / "candidate.csv", candidates)
    print(f"Completed {len(jobs)} removals with {len(candidates)} candidate groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--packs", nargs="*", type=Path, default=[])
    parser.add_argument("--removals", type=int, default=4)
    parser.add_argument("--insertions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
