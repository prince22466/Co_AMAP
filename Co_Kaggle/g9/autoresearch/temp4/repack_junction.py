"""Rebuild the lower-left patch of one-square-short n=367 packings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp2.contact_patch import patch
from autoresearch.temp2.search_gpu import recenter


N = 367
TARGET = 19.68
WINDOWS = (
    (1.25, 2.45, 2.4), (1.25, 3.55, 2.8), (2.1, 2.75, 3.0),
    (2.4, 3.9, 3.4), (3.0, 3.05, 3.65), (2.2, 4.65, 4.15),
)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = args.output / ("repair_seeds" if args.interface_slack else "full_layouts")
    candidates.mkdir()
    jobs = []
    comparison = None
    if args.min_changed:
        comparison = np.asarray(dict(groups(args.reference))[N], dtype=float)
        comparison[:, :2] *= args.stretch
    for path in args.donors:
        original = np.asarray(dict(groups(path))[N - 1], dtype=float)
        original[:, :2] *= args.stretch
        for box in args.boxes:
            if max(spans(original)) >= box - 1e-6:
                continue
            pose = recenter(original, box)
            reference = recenter(comparison, box) if comparison is not None else None
            for x, y, radius in WINDOWS:
                index = len(jobs)
                site = np.array([x, y, 0.0])
                jobs.append((path.stem, (N, pose, site, index, box, radius, args.seconds, 3), reference))
    if not jobs:
        raise ValueError("No complete-minus-one donor fits the chosen boxes")
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "trials.csv").open("x", encoding="utf-8", newline="") as file):
        queued = {pool.submit(patch, job, "sat", args.sites, True, comparison=reference,
                              min_changed=args.min_changed, interface_slack=args.interface_slack): (name, job)
                  for name, job, reference in jobs}
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("donor", "n", "index", "box", "center_x", "center_y", "radius",
                         "local_squares", "sites", "cliques", "status", "setup_seconds", "solver_seconds", "side",
                         "interface_slack"))
        for completed, future in enumerate(as_completed(queued), 1):
            name, job = queued[future]
            row, full = future.result()
            n, index, radius, *rest = row
            writer.writerow((name, n, index, job[4], *job[2][:2], radius, *rest, args.interface_slack))
            file.flush()
            if full is not None:
                output = candidates / f"trial_{index:03d}.csv"
                save_candidates(output, {N: list(decimal_rows(full))})
                print(f"{name} patch {index} yielded a layout spanning {row[-1]:.12f}", flush=True)
            if completed % 8 == 0 or completed == len(queued):
                print(f"Junction patches: {completed}/{len(queued)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("donors", type=Path, nargs="+")
    parser.add_argument("--boxes", type=float, nargs="+", default=(TARGET, 19.684))
    parser.add_argument("--stretch", type=float, default=1.0, help="Increase center spacing before the local rebuild")
    parser.add_argument("--interface-slack", type=float, default=0.0,
                        help="Allow small overlaps across the fixed boundary in seeds for pressure repair")
    parser.add_argument("--min-changed", type=int, default=0, help="Require changed centers or angles in the rebuilt patch")
    parser.add_argument("--reference", type=Path, default=Path("submissions/submission_9.csv"))
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--sites", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.seconds, args.sites, args.workers) <= 0 or args.min_changed < 0 or not 1 <= args.stretch < 1.1:
        parser.error("solver limits and worker count must be positive")
    if not 0 <= args.interface_slack <= 0.1:
        parser.error("interface slack must be between 0 and 0.1")
    run(args)
