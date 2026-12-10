"""Reflow n=367 layouts after rotating one tilted contact group."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, load_reference
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, normalize, spans, try_step
from autoresearch.temp2.rigid_seeds import contacting_groups
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, PREVIOUS, ROOT


ANGLES = (-0.024, -0.012, -0.004, -0.001, 0.001, 0.004, 0.012, 0.024)


def starts(path):
    pose = normalize(np.asarray(dict(groups(path))[N], dtype=float))
    clusters = [group for group in contacting_groups(pose) if np.all(np.abs(pose[group, 2]) > 0.1)]
    yield "control", 0.0, pose
    for cluster, group in enumerate(sorted(clusters, key=len, reverse=True)[:3], 1):
        middle = pose[group, :2].mean(axis=0)
        relative = pose[group, :2] - middle
        for angle in ANGLES:
            c, s = math.cos(angle), math.sin(angle)
            moved = pose.copy()
            moved[group, :2] = relative @ np.array(((c, s), (-s, c))) + middle
            moved[group, 2] += angle
            yield f"band_{cluster}_{len(group)}", angle, moved


def fit(library, source, move, angle, pose, before, reported):
    pressure = Pressure(library)
    aim = before - 0.0002
    initial_loss, _, _ = pressure.objective(recenter(pose, aim).ravel(), N, aim)
    best_side = math.inf
    best = None
    lowest = math.inf
    for box, limit in ((before + 0.009, 300), (aim, 650), (reported, 1050)):
        pose = pressure.repair(pose, box, limit)
        _, _, residual = pressure.objective(recenter(pose, box).ravel(), N, box)
        lowest = min(lowest, residual)
        safe = add_clearance(pose)
        if safe is not None and max(spans(safe)) < best_side:
            best_side, best = float(max(spans(safe))), safe
        if residual < 0.0025:
            normalized = normalize(pose)
            delta = linear_step(normalized, 0.008, release_upright=True, method="highs-ipm")
            candidate = None if delta is None else add_clearance(normalize(normalized + delta))
            if candidate is not None and max(spans(candidate)) < best_side:
                best_side, best = float(max(spans(candidate))), candidate
    if best is not None and best_side <= before + 0.015:
        for trust in (0.005, 0.0015):
            best = try_step(normalize(best), trust, release_upright=True, method="highs-ipm")
        best_side = float(max(spans(best)))
    rows = list(decimal_rows(best)) if best is not None and best_side < before - MIN_SIDE_GAIN else None
    return (source, move, angle, initial_loss, lowest, best_side), rows


def run(output, library, workers):
    _, lengths, _ = load_reference(BASELINE, DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv")
    before = float(lengths[N])
    with (DATED / "submission_9_frontier_gaps.csv").open(newline="", encoding="utf-8") as file:
        reported = next(float(row["reported_frontier_side"]) for row in csv.DictReader(file) if int(row["n"]) == N)
    sources = [PREVIOUS / "full_inputs" / f"{name}.csv" for name in ("reference", "border_from_330", "crop_from_368")]
    output.mkdir(parents=True, exist_ok=False)
    library = library.resolve()
    best_side = before
    selected = {}
    with (ProcessPoolExecutor(max_workers=workers) as pool,
          (output / "trials.csv").open("x", encoding="utf-8", newline="") as file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "move", "angle", "initial_loss", "lowest_violation", "best_side"))
        jobs = [pool.submit(fit, library, path.stem, move, angle, pose, before, reported)
                for path in sources for move, angle, pose in starts(path)]
        for index, job in enumerate(as_completed(jobs), 1):
            trial, rows = job.result()
            writer.writerow(trial)
            file.flush()
            side = trial[-1]
            if rows is not None and side < best_side:
                best_side, selected = side, {N: rows}
                save_candidates(output / "candidate.csv", selected)
                print(f"Rigid turn produced a floating-point side of {side:.12f}", flush=True)
            if index % 8 == 0 or index == len(jobs):
                print(f"Rigid turns {index}/{len(jobs)}", flush=True)
    save_candidates(output / "candidate.csv", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args.output, args.library, args.workers)
