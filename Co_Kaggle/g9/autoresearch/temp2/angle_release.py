"""Try sequential LP refinement with every tile free to rotate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side, groups
from autoresearch.common.polish import GAIN_FLOOR, decimal_rows, normalize, spans, try_step
from autoresearch.common.score_official import score_from_lengths, verify
from autoresearch.temp2.search_gpu import reference_pose, save_candidates


def refine(job):
    n, baseline, before, method = job
    started = time.perf_counter()
    pose = normalize(baseline)
    for trust in (0.008, 0.004, 0.0015, 0.0004):
        pose = try_step(pose, trust, release_upright=True, method=method)
    observed = float(max(spans(pose)))
    certified = None
    if observed < before - GAIN_FLOOR:
        rows = list(decimal_rows(pose))
        _, _, exact, _ = verify((n, rows))
        if exact is not None and float(exact) < before - GAIN_FLOOR:
            certified = exact, rows
    upright = np.abs(baseline[:, 2]) <= 1e-10
    turned = int(np.sum(upright & (np.abs(pose[:, 2]) > 1e-7)))
    return n, before, observed, turned, time.perf_counter() - started, certified


def run(args):
    receipt, lengths, layouts = load_reference(args.baseline, args.receipt, args.sides)
    sizes = [int(line.split()[0]) for line in args.targets.read_text(encoding="utf-8").splitlines()]
    if args.seeds is None:
        jobs = [(n, reference_pose(n, layouts), float(lengths[n]), args.method)
                for n in sizes if lengths[n] is not None]
    else:
        seeds = dict(groups(args.seeds))
        jobs = [(n, np.asarray(seeds[n], dtype=float), float(lengths[n] or grid_side(n)), args.method)
                for n in sizes if n in seeds]
    args.output.mkdir()
    selected = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as file,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        table = csv.writer(file, lineterminator="\n")
        table.writerow(("n", "old_side", "measured_side", "upright_tiles_rotated", "seconds", "verified_side"))
        for n, before, observed, turned, seconds, certified in pool.map(refine, jobs):
            exact = ""
            if certified is not None:
                exact, selected[n] = certified
                lengths[n] = exact
                save_candidates(args.output / "candidate.csv", selected)
            table.writerow((n, before, observed, turned, seconds, exact))
            file.flush()

    save_candidates(args.output / "candidate.csv", selected)
    report = {
        "baseline_sha256": receipt["sha256"],
        "baseline_score": receipt["official_metric_score"],
        "merged_score": score_from_lengths(lengths),
        "solver": args.method,
        "tried_sizes": len(jobs),
        "improved_sizes": sorted(selected),
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sides", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--method", choices=("highs-ds", "highs-ipm"), default="highs-ds")
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
