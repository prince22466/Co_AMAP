"""Repack fixed-angle squares while varying the separating faces near contacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.common.score_official import load_sides


def control():
    rng = np.random.default_rng(413)
    grid = np.array([(x + 0.5, y + 0.5, 0.0) for x in range(2) for y in range(2)])
    improved = 0
    cases = 24
    for _ in range(cases):
        pose = grid + rng.uniform(-0.027, 0.027, grid.shape)
        system = Contacts(pose, 0.085)
        start = system.lp(2)
        switches = system.pick_switches(start, 6)
        leaves = [system.lp(2, switches[np.array(bits, dtype=bool)])
                  for bits in product((False, True), repeat=len(switches))]
        best = min(r.fun for r in leaves if r.success)
        result = system.mixed(switches, 3)
        if not result.success or abs(result.fun - best) > 3e-8 or system.realized(result)[1] is None:
            raise RuntimeError(f"Mixed contact model disagrees with enumeration: {result.message}")
        improved += result.fun < start.fun - 1e-7
    if not improved:
        raise RuntimeError("The control did not exercise a beneficial branch switch")
    print(f"Agreed with exhaustive face assignments in {cases} controls. Improved {improved} fixed-face results.")


def trial(n, source, before, poses, trust, limit, seconds):
    start = perf_counter()
    model = Contacts(np.asarray(poses, dtype=float), trust)
    fixed = model.lp(min(5, seconds))
    selected = model.pick_switches(fixed, limit)
    trials = []
    best_side = before
    best = None

    def record(method, result, changes=0, bound=math.nan):
        nonlocal best_side, best
        side, pose = model.realized(result)
        if side < best_side - 1e-9:
            best_side, best = side, list(decimal_rows(pose))
        trials.append((n, source, trust, method, before, model.side, side, len(selected), changes,
                       result.status, bound, perf_counter() - start))

    record("fixed", fixed)
    if len(selected):
        relaxed = model.lp(min(5, seconds), released=selected)
        if relaxed.success:
            switches = model.choose_faces(selected, relaxed)
            closed = model.lp(min(5, seconds), switches=switches)
            record("reclosed", closed, len(switches), model.side + relaxed.fun)
        mixed = model.mixed(selected, seconds)
        count = np.count_nonzero(mixed.x[len(model.cost):] > 0.5) if mixed.x is not None else 0
        dual_bound = getattr(mixed, "mip_dual_bound", None)
        record("mixed", mixed, count, model.side + dual_bound if dual_bound is not None else math.nan)
    return trials, best_side, best


def run(args):
    sides = load_sides(args.sides)
    size_set = set(args.sizes)
    jobs = [(n, path.stem, float(sides[n] or grid_side(n)), pose, trust, args.switches, args.seconds)
            for path in args.inputs for n, pose in groups(path) if not size_set or n in size_set
            for trust in args.trust]
    if not jobs:
        raise ValueError("No source layouts match the selected sizes")
    args.output.mkdir(parents=True, exist_ok=False)
    winners = {}
    best = {}
    with ((args.output / "trials.csv").open("w", newline="", encoding="utf-8") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle)
        writer.writerow(("n", "source", "trust", "method", "reference_side", "seed_side", "side",
                         "eligible_switches_used", "changed_faces", "status", "model_lower_bound", "elapsed"))
        pending = [pool.submit(trial, *job) for job in jobs]
        for index, result in enumerate(as_completed(pending), 1):
            rows, side, pose = result.result()
            writer.writerows(rows)
            handle.flush()
            n = rows[0][0]
            if pose is not None and side < best.get(n, math.inf):
                best[n], winners[n] = side, pose
                save_candidates(args.output / "candidate.csv", winners)
                print(f"n={n} offers {side:.12f}", flush=True)
            if index % 8 == 0:
                print(f"Completed {index} of {len(pending)} starts", flush=True)
    save_candidates(args.output / "candidate.csv", winners)
    print(f"Completed {len(jobs)} starts with {len(winners)} floating-point offers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--sides", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[])
    parser.add_argument("--trust", nargs="+", type=float, default=[0.06])
    parser.add_argument("--switches", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    if args.control:
        control()
    else:
        if not args.inputs or args.sides is None or args.output is None:
            parser.error("a search requires inputs, --sides, and --output")
        if min(args.trust) <= 0 or args.seconds <= 0 or args.switches < 0 or args.workers < 1:
            parser.error("trust, seconds, and workers must be positive, and switches must be nonnegative")
        run(args)
