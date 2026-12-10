"""Benchmark and reuse a simplex basis across wall changes in a packing LP."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import highspy as highs
import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, spans, try_step
from autoresearch.common.warm_lp import MODES, WallSweep


ROOT = Path("autoresearch")
BASELINE = Path("submissions/submission_9.csv")
BUNDLE = ROOT / "temp2/best"


def run(output, extra, reps, seconds):
    receipt, lengths, layouts = load_reference(BASELINE, BUNDLE / "result.json", BUNDLE / "submission_details.csv")
    if extra:
        seeds = [(path.name, n, poses) for path in extra for n, poses in groups(path)]
    else:
        seeds = [("submission_9", n, layouts[n]) for n in (332, 414, 730, 864, 914)]
        for path, target in ((ROOT / "temp2/rectangle_composition/warm_seeds.csv", 414),
                             (ROOT / "temp2/rectangle_composition/n730_refined_seed.csv", 730)):
            seeds.extend((path.stem, n, rows) for n, rows in groups(path) if n == target)
    output.mkdir(parents=True, exist_ok=False)
    rows, candidates, best_sides = [], {}, {}
    shorter_seeds, seed_sides = {}, {}
    checked = 0
    with (output / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = None
        for source, n, seed in seeds:
            sweep = WallSweep(seed)
            original = np.asarray(seed, dtype=float)
            before = float(lengths[n] or grid_side(n))
            initial = float(max(spans(original)))
            best_side, best_pose = initial, original
            for repetition in range(reps):
                objectives = {}
                modes = MODES[repetition % len(MODES):] + MODES[:repetition % len(MODES)] if not extra else ("warm-simplex",)
                for mode in modes:
                    for step, (trial, pose) in enumerate(sweep.sweep(mode, seconds)):
                        row = {"n": n, "source": source, "repeat": repetition, "step": step,
                               "columns": sweep.matrix.shape[1], "rows": sweep.matrix.shape[0], **trial}
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                        value = trial["objective"]
                        if value is not None:
                            if step in objectives:
                                checked += 1
                                if abs(objectives[step] - value) > 3e-8:
                                    raise RuntimeError(f"Different LP optima for {source}, {n}, step {step}")
                            objectives[step] = value
                        if pose is not None and trial["realized_side"] < best_side:
                            best_side, best_pose = trial["realized_side"], pose
            if extra and best_side <= before + 0.035:
                for trust in (0.008, 0.004, 0.0015):
                    best_pose = try_step(normalize(best_pose), trust, release_upright=True, method="highs-ipm")
                best_side = float(max(spans(best_pose)))
            if best_side < best_sides.get(n, before) - 1e-8:
                best_sides[n], candidates[n] = best_side, list(decimal_rows(best_pose))
            if extra and best_side < min(initial - 1e-8, seed_sides.get(n, float("inf"))):
                seed_sides[n], shorter_seeds[n] = best_side, list(decimal_rows(best_pose))
            handle.flush()
            print(f"n={n} {source}: best side {best_side:.12f}, reference {before:.12f}", flush=True)
    save_candidates(output / "offers.csv", candidates)
    if extra:
        save_candidates(output / "shorter_seeds.csv", shorter_seeds)
    metrics = {}
    for mode in MODES:
        cases = [row for row in rows if row["mode"] == mode]
        if cases:
            repeat_solves = [row for row in cases if row["step"] > 0]
            metrics[mode] = {"solves": len(cases), "optimal": sum(row["status"] == "Optimal" for row in cases),
                             "basis_reuse": sum(row["basis_reused"] for row in cases),
                             "cold_fallbacks": sum(bool(row["fallback"]) for row in cases),
                             "total_seconds": sum(row["seconds"] for row in cases),
                             "median_seconds": median(row["seconds"] for row in cases),
                             "repeat_median_seconds": median(row["seconds"] for row in repeat_solves)}
    result = {"reference_sha256": receipt["sha256"], "highs": highs.Highs().version(), "layouts": len(seeds),
              "objective_agreements": checked, "floating_offers": sorted(candidates),
              "shorter_seeds": seed_sides, "metrics": metrics}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--polish", nargs="+", default=[], type=Path)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    if args.reps <= 0 or args.seconds <= 0:
        parser.error("--reps and --seconds must be positive")
    run(args.output, args.polish, args.reps, args.seconds)
