"""Carry verified layouts between neighboring shells, then squeeze the new layout.

The shell construction and squeeze use Sergio Fernández Rubio's Apache-2.0
family_step.py. Source and attribution are in family_transfer/vendor/NOTICE.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans
from autoresearch.temp2.search_gpu import save_candidates


VENDOR = Path(__file__).with_name("family_transfer") / "vendor"
sys.path.insert(0, str(VENDOR))
import family_step as family


def plan(layouts, lengths, margin):
    readable = 0
    jobs = []
    for donor, pose in sorted(layouts.items()):
        if donor < 150:
            continue
        try:
            parsed = family.read_any(pose, donor)
        except family.Unreadable:
            continue
        readable += 1
        neighbors = family.targets_of(donor, parsed["m"])
        for direction in ("down", "up"):
            n = neighbors[direction, 1]
            if not 1 <= n <= 1000:
                continue
            old = float(lengths[n]) if lengths[n] else grid_side(n)
            estimate = family.formula_side(parsed, direction)
            if not math.isfinite(estimate) or estimate > old + margin:
                continue
            merit = (old - estimate) / math.sqrt(n)
            jobs.append((merit, n, donor, direction, old, estimate))
    return readable, sorted(jobs, reverse=True)


def trial(n, donor, direction, old, pose, target_pose, seconds):
    start = time.monotonic()
    best_side = math.inf
    best = None
    source = ""
    failures = []
    family.set_limit(seconds)
    try:
        parsed = family.read_any(pose, donor)
        candidate, info = family.build(parsed, direction)
        if len(candidate) != n:
            raise RuntimeError(f"shell step {donor} to {n} returned {len(candidate)} squares")
        for swap in (False, True):
            if swap and (target_pose is None or time.monotonic() - start > seconds * 0.7):
                continue
            technique = "far_zone" if swap else "shell"
            try:
                seed = family.swap_far(candidate, info, parsed, target_pose, n) if swap else candidate
                packed, _, _ = family.squeeze(seed, iters=28, fq=False, apart=0.03 if direction == "up" else None)
            except family.Unreadable as exc:
                failures.append(f"{technique}: {exc}")
                continue
            checked = add_clearance(normalize(packed))
            if checked is None:
                continue
            side = float(max(spans(checked)))
            if side < best_side:
                best_side, source = side, technique
                best = list(decimal_rows(checked)) if side < old - 1e-8 else None
    except family.Unreadable as exc:
        failures.append(str(exc))
    finally:
        family.set_limit(None)
    return best_side, best, source, time.monotonic() - start, "; ".join(failures)


def main(args):
    reference, lengths, entries = load_reference(args.baseline, args.report, args.sides)
    layouts = {n: np.asarray(rows, dtype=float) for n, rows in entries.items()}
    readable, jobs = plan(layouts, lengths, args.margin)
    print(f"baseline={reference['official_metric_score']:.12f}, readable donors={readable}, ranked trials={len(jobs)}",
          flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "plan.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("predicted_gain", "n", "donor", "direction", "old_side", "predicted_side"))
        writer.writerows(jobs)

    sides, winners = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "trials.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "donor", "direction", "old_side", "predicted_side", "new_side", "method", "seconds", "details"))
        pending = {
            pool.submit(trial, n, donor, direction, old, layouts[donor], layouts.get(n), args.seconds):
            (n, donor, direction, old, estimate)
            for _, n, donor, direction, old, estimate in jobs[:args.limit]
        }
        for index, result in enumerate(as_completed(pending), 1):
            n, donor, direction, old, estimate = pending[result]
            side, rows, method, seconds, details = result.result()
            writer.writerow((n, donor, direction, old, estimate, side, method, seconds, details))
            handle.flush()
            if rows is not None and side < sides.get(n, old):
                sides[n], winners[n] = side, rows
                save_candidates(args.output / "candidate.csv", winners)
                print(f"n={n} from {donor} {direction}: {old:.12f} -> {side:.12f}", flush=True)
            if index % 20 == 0:
                print(f"{index}/{len(pending)} trials", flush=True)
    save_candidates(args.output / "candidate.csv", winners)
    print(f"candidate groups={len(winners)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.012)
    parser.add_argument("--seconds", type=float, default=14)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args())
