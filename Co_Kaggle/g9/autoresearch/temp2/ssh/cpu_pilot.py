"""Run the large-size rigid-group pilot with CPU linear programming."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from autoresearch.common.geometry import grid_side, groups
from autoresearch.common.metric_v20 import METRIC_VERSION
from autoresearch.common.polish import (
    GAIN_FLOOR, add_clearance, decimal_rows, normalize, polish, spans, try_step,
)
from autoresearch.common.score_official import file_hash, load_sides, score_from_lengths, verify
from autoresearch.temp2.rigid_seeds import rigid_layouts
from autoresearch.temp2.search_gpu import reference_pose, save_candidates


SIZES = (962, 914, 804, 915, 901, 976, 819, 1000)
STARTS = 8
SEED = 218617


def load_pilot_reference(data):
    receipt = json.loads((data / "submission_8.json").read_bytes())
    sides = data / "submission_8_verified_sides.csv"
    lengths = load_sides(sides)
    layouts = dict(groups(data / "pilot_layouts.csv"))
    if (receipt["official_metric_version"] != METRIC_VERSION or receipt["rejected"]
            or file_hash(sides) != receipt["sides_sha256"]):
        raise ValueError("The CPU pilot needs the verified v20 baseline side table")
    if not math.isclose(score_from_lengths(lengths), receipt["official_metric_score"], rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("The side table does not reconstruct the baseline score")
    if layouts.keys() != {n for n in SIZES if lengths[n] is not None}:
        raise ValueError("The input archive does not contain the expected pilot layouts")
    return receipt, lengths, layouts


def search_puzzle(job):
    n, baseline, before = job
    started = time.perf_counter()
    rng = np.random.default_rng(SEED + n)
    origins = [("control", baseline)]
    families, seeds = rigid_layouts(origins, STARTS, rng)

    attempts = []
    _, _, _, _, control = polish((n, baseline, 2))
    if control is not None:
        attempts.append((max(spans(control)), "control", control))
    for family, proposed in zip(families[1:], seeds[1:], strict=True):
        pose = normalize(baseline + 0.25 * (proposed - baseline))
        for trust in (0.008, 0.004):
            pose = try_step(pose, trust)
        safe = add_clearance(normalize(pose))
        if safe is not None:
            attempts.append((max(spans(safe)), family, safe))

    best_side = before
    best = None
    family = ""
    for side, method, pose in sorted(attempts, key=lambda attempt: attempt[0]):
        if side >= best_side - GAIN_FLOOR:
            break
        rows = list(decimal_rows(pose))
        _, _, exact, _ = verify((n, rows))
        if exact is not None and float(exact) < best_side - GAIN_FLOOR:
            best_side, best, family = float(exact), (exact, rows), method

    elapsed = time.perf_counter() - started
    return n, before, best_side, elapsed, family, best


def run(data, output, workers):
    started = time.perf_counter()
    receipt, lengths, layouts = load_pilot_reference(data)
    jobs = [(n, reference_pose(n, layouts), float(lengths[n]) if lengths[n] else grid_side(n))
            for n in SIZES]
    output.mkdir()
    selected = {}
    with ((output / "trials.csv").open("w", encoding="utf-8", newline="") as file,
          ProcessPoolExecutor(max_workers=workers) as pool):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "starts", "old_side", "best_side", "search_seconds", "certified_gain", "family"))
        for n, before, best_side, elapsed, family, best in pool.map(search_puzzle, jobs):
            if best is not None:
                lengths[n], selected[n] = best
                save_candidates(output / "candidate.csv", selected)
            gain = (before - best_side) / math.sqrt(n)
            writer.writerow((n, STARTS, before, best_side, elapsed, gain, family))
            file.flush()
            print(f"n={n} CPU {elapsed:.2f}s, side {before:.10f} to {best_side:.10f}, gain {gain:.3g}", flush=True)

    save_candidates(output / "candidate.csv", selected)
    result = {
        "baseline_sha256": receipt["sha256"],
        "baseline_score": receipt["official_metric_score"],
        "merged_score": score_from_lengths(lengths),
        "improved_sizes": sorted(selected),
        "sizes": list(SIZES),
        "starts_per_size": STARTS,
        "workers": workers,
        "seed": SEED,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.data, args.output, args.workers)
