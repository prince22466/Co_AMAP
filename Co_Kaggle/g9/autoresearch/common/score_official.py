"""Verify decimal packing coordinates with the pinned Kaggle v20 metric."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path

from . import metric_v20
from .geometry import SIZES, groups


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(job):
    n, rows = job
    entries = [{"square_id": str(i), "x": x, "y": y, "angle": a}
               for i, (x, y, a) in enumerate(rows)]
    return metric_v20.evaluate_single_puzzle(n, entries)


def verify_groups(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1 or len(jobs) <= 1:
        return list(map(verify, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(verify, jobs))


def load_sides(path):
    lengths = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for expected, row in zip(SIZES, csv.DictReader(file), strict=True):
            length = float(row["L"])
            if int(row["n"]) != expected or not math.isfinite(length) or length < 0:
                raise ValueError(f"{path}: invalid verified side for n={expected}")
            lengths[expected] = row["L"] if length else None
    return lengths


def score_from_lengths(lengths):
    return sum(metric_v20.infeasible_score(n) if lengths[n] is None
               else max(0.0, metric_v20.score_puzzle(n, float(lengths[n]))) for n in SIZES)


def write_sides(path, lengths):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "L"))
        writer.writerows((n, lengths[n] or 0) for n in SIZES)


def smoke():
    cases = {
        "exact_contact": ([(0, 0, 0), (1, 0, 0)], True),
        "overlap": ([(0, 0, 0), (0.99, 0, 0)], False),
        "rotated_tiny_gap": ([(0, 0, "0.7853981633974483"),
                              (0.7071067811876, 0.7071067811876, "0.7853981633974483")], True),
        "rotated_tiny_overlap": ([(0, 0, "0.7853981633974483"),
                                  (0.70710678118646, 0.70710678118646, "0.7853981633974483")], False),
        "bad_decimal": ([(0, 0, 0), ("sqrt(2)", 0, 0)], False),
        "duplicate_id": ([(0, 0, 0), (2, 0, 0)], False),
        "missing_square": ([(0, 0, 0)], False),
    }
    results = {}
    for name, (points, expected) in cases.items():
        entries = [{"square_id": str(0 if name == "duplicate_id" else i),
                    "x": str(x), "y": str(y), "angle": str(angle)}
                   for i, (x, y, angle) in enumerate(points)]
        result = metric_v20.evaluate_single_puzzle(2, entries)
        if (result[2] is not None) != expected:
            raise AssertionError((name, result))
        results[name] = result
    print(json.dumps(results, indent=2))


def evaluate(path, output_dir, workers):
    output_dir.mkdir(parents=True, exist_ok=False)
    digest = file_hash(path)
    layouts = list(groups(path))
    checked = verify_groups(layouts, workers)
    if file_hash(path) != digest:
        raise ValueError(f"{path}: CSV changed during scoring")

    lengths = dict.fromkeys(SIZES)
    rejected = {}
    scores = {}
    for n, value, length, reason in checked:
        lengths[n] = length
        scores[n] = value
        if length is None:
            rejected[n] = reason
    total = sum(scores[n] if n in scores else metric_v20.infeasible_score(n) for n in SIZES)
    if not math.isclose(total, score_from_lengths(lengths), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Reported sides do not reconstruct the v20 score")

    sides_path = output_dir / "submission_details.csv"
    write_sides(sides_path, lengths)
    report = {
        "csv": str(path),
        "rows": sum(n for n, _ in layouts),
        "official_metric_version": metric_v20.METRIC_VERSION,
        "official_metric_score": total,
        "accepted": len(layouts) - len(rejected),
        "grid_fallback": len(SIZES) - len(layouts) + len(rejected),
        "rejected": rejected,
        "sha256": digest,
        "sides_sha256": file_hash(sides_path),
    }
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return not rejected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if bool(args.csv) != bool(args.output_dir) or not (args.csv or args.smoke):
        parser.error("provide a CSV with --output-dir, or use --smoke")
    if args.smoke:
        smoke()
    if args.csv and not evaluate(args.csv, args.output_dir, args.workers):
        raise SystemExit(1)
