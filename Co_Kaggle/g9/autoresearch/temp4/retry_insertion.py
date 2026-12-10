"""Reproduce the closest patch insertions and try alternate compression schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, load_reference
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, normalize, spans, try_step
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, ROOT


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def replay(seed_file, metadata, index, starts, target, initial_loss):
    with seed_file.open(encoding="ascii") as file:
        next(file)
        original = np.array([line.split() for line in file], dtype=float)
    donor = recenter(original, target)
    focus = None
    if metadata["patch_radius"]:
        center = np.array([float(metadata["patch_x"]), float(metadata["patch_y"])])
        focus = (center + donor[0, :2] - original[0, :2], float(metadata["patch_radius"]))
    sites = list(insertions(donor, target, starts, focus=focus))
    if index < len(sites) and abs(sites[index][0] - initial_loss) < 1e-10:
        return sites[index][1]
    return min(sites, key=lambda site: abs(site[0] - initial_loss))[1]


def deepen(library, seed_file, metadata, index, starts, target, before, margin, initial_loss):
    pressure = Pressure(library)
    pose = replay(seed_file, metadata, index, starts, target, initial_loss)
    for box, limit in ((target + margin, 230), (target + margin * 0.3, 380), (target, 850)):
        pose = pressure.repair(pose, box, limit)
    _, _, replayed = pressure.objective(recenter(pose, target).ravel(), N, target)

    near_incumbent = before - 0.00008
    options = [
        ("reported", ((target, 2200),)),
        ("near_incumbent", ((near_incumbent, 2100),)),
        ("loosen_then_shrink", ((before + 0.037, 750), (near_incumbent, 1500), (target, 1300))),
    ]
    results = []
    best_side = math.inf
    best = None
    for method, boxes in options:
        current = pose.copy()
        for box, limit in boxes:
            current = pressure.repair(current, box, limit)
            safe = add_clearance(current)
            if safe is not None and max(spans(safe)) < best_side:
                best_side, best = float(max(spans(safe))), safe
        _, _, residual_at_box = pressure.objective(recenter(current, box).ravel(), N, box)
        _, _, residual_at_target = pressure.objective(recenter(current, target).ravel(), N, target)
        current = normalize(current)
        delta = linear_step(current, 0.012, time_limit=2, release_upright=True, method="highs-ipm")
        fitted = None if delta is None else add_clearance(normalize(current + delta))
        if fitted is not None and max(spans(fitted)) < best_side:
            best_side, best = float(max(spans(fitted))), fitted
        results.append((metadata["seed"], index, method, box, residual_at_box, residual_at_target, best_side, replayed))
    if best is not None and best_side < before + 0.01:
        for trust in (0.006, 0.002, 0.0006):
            best = try_step(normalize(best), trust, release_upright=True, method="highs-ipm")
        best_side = float(max(spans(best)))
    rows = list(decimal_rows(best)) if best is not None and best_side < before - MIN_SIDE_GAIN else None
    return results, best_side, rows


def select_starts(args, metadata):
    if args.selection is not None:
        return [(row["seed"], int(row["start"]), float(row["warm_margin"]), float(row["previous_violation"]),
                 float(row["initial_loss"])) for row in read_rows(args.selection)]
    finished = read_rows(args.parent / "progress.csv")
    skip = {row["seed"] for path in args.exclude for row in read_rows(path)}
    by_seed = sorted((row for row in finished if row["lowest_insertion_violation"] and row["seed"] not in skip),
                     key=lambda row: float(row["lowest_insertion_violation"]))
    selected = []
    seen = {metadata[seed]["pair"] for seed in skip}
    for row in by_seed:
        seed = row["seed"]
        if metadata[seed]["pair"] in seen or int(row["insertion_starts"]) == 0:
            continue
        trials = read_rows(args.parent / seed / "insertion_trials.csv")
        best = min(trials, key=lambda trial: (float(trial["violation"]), float(trial["final_loss"])))
        selected.append((seed, int(best["start"]), float(best["warm_margin"]), float(best["violation"]),
                         float(best["initial_loss"])))
        seen.add(metadata[seed]["pair"])
        if len(selected) == args.top:
            break
    return selected


def run(args):
    _, lengths, _ = load_reference(BASELINE, DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv")
    before = float(lengths[N])
    target = next(float(row["reported_frontier_side"]) for row in read_rows(DATED / "submission_9_frontier_gaps.csv")
                  if int(row["n"]) == N)
    metadata = {row["seed"]: row for row in read_rows(args.parent / "seeds.csv")}
    selected = select_starts(args, metadata)
    if not selected:
        raise ValueError("No insertion starts available to replay")

    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "selected.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "start", "warm_margin", "previous_violation", "initial_loss"))
        writer.writerows(selected)
    candidates = {}
    best_side = before
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "trials.csv").open("x", encoding="utf-8", newline="") as file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "start", "method", "final_box", "violation_at_final_box",
                         "violation_at_reported_box", "best_safe_side_before_polish", "replayed_violation"))
        jobs = [pool.submit(deepen, args.library.resolve(), args.parent / seed / "row_seed.txt", metadata[seed],
                            index, args.starts, target, before, margin, loss) for seed, index, margin, _, loss in selected]
        for job in as_completed(jobs):
            trials, side, rows = job.result()
            writer.writerows(trials)
            file.flush()
            name = trials[0][0]
            print(f"{name} retry lowest reported-box violation {min(row[5] for row in trials):.8g}", flush=True)
            if rows is not None and side < best_side:
                best_side, candidates[N] = side, rows
                save_candidates(args.output / "candidate.csv", candidates)
    save_candidates(args.output / "candidate.csv", candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--starts", type=int, default=6, help="Number of sites requested by the original sweep")
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument("--exclude", type=Path, nargs="*", default=())
    filters.add_argument("--selection", type=Path, help="Replay a previously saved selected.csv")
    args = parser.parse_args()
    if min(args.starts, args.top, args.workers) < 1:
        parser.error("starts, top, and workers must be positive")
    run(args)
