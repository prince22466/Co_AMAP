"""Fit complete-minus-one layouts from the verified n=368 incumbent."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, load_reference
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, spans
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, ROOT
from autoresearch.temp4.fit_junction import TARGET, evaluate, fit


def screen(library, donor, dropped):
    native = Pressure(library)
    pose = np.delete(donor, dropped, axis=0)
    pose = native.repair(pose, TARGET + 0.011, 170)
    pose = native.repair(pose, TARGET, 420)
    pose, (worst, loss) = evaluate(native, pose, TARGET)
    safe = add_clearance(pose)
    length = float(max(spans(safe))) if safe is not None else math.inf
    return dropped, worst, loss, length, pose, safe


def run(args):
    _, lengths, layouts = load_reference(BASELINE, DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv")
    before = float(lengths[N])
    donor = np.asarray(layouts[N + 1], dtype=float)
    library = args.library.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    near = []
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "screen.csv").open("x", encoding="utf-8", newline="") as file):
        queued = [pool.submit(screen, library, donor, dropped) for dropped in range(len(donor))]
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("dropped", "violation", "loss", "clearance_side"))
        for i, future in enumerate(as_completed(queued), 1):
            dropped, worst, loss, length, pose, safe = future.result()
            writer.writerow((dropped, worst, loss, length))
            file.flush()
            near.append((dropped, worst, loss, pose))
            if length < before - MIN_SIDE_GAIN:
                coordinates = list(decimal_rows(safe))
                _, _, side, _ = verify((N, coordinates))
                if side is not None and float(side) < before - MIN_SIDE_GAIN:
                    save_candidates(args.output / f"full_drop_{dropped}.csv", {N: coordinates})
                    print(f"Deletion {dropped}: verified side {side}", flush=True)
            if i % 32 == 0 or i == len(queued):
                smallest = min(row[1] for row in near)
                print(f"Neighbor deletions: {i}/{len(queued)}, best target violation {smallest:.8g}", flush=True)

    ordered = sorted(near, key=lambda row: (row[1], row[2]))
    leaders = ordered[:args.deep]
    np.savez_compressed(args.output / "shortlist.npz",
                        drops=[row[0] for row in leaders], poses=[row[-1] for row in leaders])
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "refits.csv").open("x", encoding="utf-8", newline="") as file):
        jobs = {pool.submit(fit, library, f"drop_{dropped}", pose, 0, 367200 + dropped, 7): dropped
                for dropped, _, _, pose in leaders}
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "variant", "initial_violation", "final_violation", "loss",
                         "lp_trials", "clearance_side", "verified_side", "reason"))
        for i, future in enumerate(as_completed(jobs), 1):
            row, feasible, _ = future.result()
            dropped = jobs[future]
            side = None
            reason = ""
            if feasible is not None and row[-1] < before - MIN_SIDE_GAIN:
                coordinates = list(decimal_rows(feasible))
                _, _, side, reason = verify((N, coordinates))
                if side is not None and float(side) < before - MIN_SIDE_GAIN:
                    save_candidates(args.output / f"refit_drop_{dropped}.csv", {N: coordinates})
                    print(f"Deletion refit {dropped}: verified side {side}", flush=True)
            writer.writerow((*row, side, reason))
            file.flush()
            if i % 8 == 0 or i == len(jobs):
                print(f"Neighbor refits: {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deep", type=int, default=12)
    args = parser.parse_args()
    if min(args.workers, args.deep) < 1:
        parser.error("workers and deep must be positive")
    run(args)
