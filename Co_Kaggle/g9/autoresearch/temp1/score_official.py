"""Score the actual decimal CSV using the published Kaggle evaluator."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

from profile_baselines import WORK, groups
import metric_v20
import pandas as pd


def smoke():
    cases = {
        "exact_contact": [(0, 0, 0), (1, 0, 0)],
        "overlap": [(0, 0, 0), (0.99, 0, 0)],
        "rotated_tiny_gap": [(0, 0, "0.7853981633974483"), (0.7071067811876,
                             0.7071067811876, "0.7853981633974483")],
        "rotated_tiny_overlap": [(0, 0, "0.7853981633974483"), (0.70710678118646,
                                 0.70710678118646, "0.7853981633974483")],
        "bad_decimal": [(0, 0, 0), ("sqrt(2)", 0, 0)],
        "duplicate_id": [(0, 0, 0), (2, 0, 0)],
        "missing_square": [(0, 0, 0)],
    }
    results = {}
    for name, points in cases.items():
        rows = [
            {"square_id": str(i if name != "duplicate_id" else 0),
             "x": str(x), "y": str(y), "angle": str(angle)}
            for i, (x, y, angle) in enumerate(points)
        ]
        result = metric_v20.evaluate_single_puzzle(2, rows)
        results[name] = result
        if (result[2] is not None) != (name in {"exact_contact", "rotated_tiny_gap"}):
            raise AssertionError((name, result))
    print(json.dumps(results, indent=2))


def evaluate(path):
    present = {n for n, _ in groups(path)}
    submission = pd.read_csv(path, dtype={"x": str, "y": str, "angle": str})
    solution = pd.DataFrame({"id": range(1000), "n": range(1, 1001)})
    run_directory = WORK / f"official_{path.stem}"
    run_directory.mkdir(exist_ok=True)
    os.chdir(run_directory)
    start = time.perf_counter()
    value = metric_v20.score(solution, submission, "id")
    details_path = run_directory / "submission_details.csv"
    with details_path.open(newline="") as file:
        detail = {int(row["n"]): float(row["L"]) for row in csv.DictReader(file)}
    assert set(detail) == set(range(1, 1001))
    accepted = {n for n, length in detail.items() if length > 0}
    rejected = sorted(present - accepted)
    reconstructed = math.fsum(
        (length if length > 0 else math.ceil(math.sqrt(n))) / math.sqrt(n) - 1
        for n, length in detail.items()
    )
    assert accepted <= present and math.isclose(value, reconstructed, abs_tol=1e-12)
    report = {
        "csv": str(path),
        "rows": len(submission),
        "official_metric_version": 20,
        "official_metric_score": value,
        "accepted": len(accepted),
        "grid_fallback": 1000 - len(accepted),
        "rejected": rejected,
        "seconds": round(time.perf_counter() - start, 2),
    }
    (run_directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if rejected:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    if args.csv:
        evaluate(args.csv.resolve())
