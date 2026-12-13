"""Audit the exact candidate bytes and two pandas CSV serialization paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import io
import json
from pathlib import Path

import pandas as pd

from autoresearch.common.geometry import SIZES, grid_side, groups
from autoresearch.common.score_official import file_hash, metric_v20, verify


def audit(job):
    mode, n, rows = job
    return mode, verify((n, rows))


def collect(path, modes, workers):
    # groups() checks actual ID ordering, group completeness, and finiteness.
    source = dict(groups(path))
    jobs = [("decimal", n, rows) for n, rows in source.items()]
    for mode in modes:
        precision = {} if mode == "default" else {"float_precision": mode}
        frame = pd.read_csv(path, **precision)
        transported = {}
        for row in csv.DictReader(io.StringIO(frame.to_csv(index=False))):
            n, square_id, global_id = map(int, (row["n"], row["square_id"], row["id"]))
            rows = transported.setdefault(n, [])
            if n not in source or square_id != len(rows) or global_id != n*(n-1)//2+square_id:
                raise ValueError(f"{mode}: unexpected n/id: {n}/{global_id}")
            rows.append(tuple(row[key] for key in ("x", "y", "angle")))
        if {n: len(rows) for n, rows in transported.items()} != {n: len(rows) for n, rows in source.items()}:
            raise ValueError(f"{mode}: altered group membership")
        jobs.extend((mode, n, rows) for n, rows in transported.items())
    measured = {mode: {} for mode in ("decimal", *modes)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for mode, (n, score, certified_side, reason) in pool.map(audit, jobs, chunksize=4):
            measured[mode][n] = (score, certified_side, reason)
    reports = {}
    grid = {n: (metric_v20.infeasible_score(n), None, "omitted/grid fallback") for n in SIZES}
    for mode, values in measured.items():
        reports[mode] = {"score": sum(values.get(n, grid[n])[0] for n in SIZES),
                         "accepted": sum(x[1] is not None for x in values.values()),
                         "omitted": len(SIZES)-len(values),
                         "rejected": {n: x[2] for n, x in values.items() if x[1] is None}}
    return measured, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--target", type=float)
    parser.add_argument("--round-trip-only", action="store_true")
    args = parser.parse_args()
    digest = file_hash(args.csv)
    modes = ("round_trip",) if args.round_trip_only else ("round_trip", "default")
    measured, reports = collect(args.csv, modes, args.workers)
    if file_hash(args.csv) != digest:
        raise ValueError(f"{args.csv}: changed during evaluation")
    args.out.mkdir(parents=True, exist_ok=False)
    reference = measured["decimal"]
    for mode, values in measured.items():
        changes = [n for n in reference if values[n][:2] != reference[n][:2]]
        reports[mode]["different_side_or_score"] = len(changes)
        reports[mode]["largest_abs_side_delta"] = str(max((
            abs(Decimal(values[n][1])-Decimal(reference[n][1]))
            for n in changes if values[n][1] is not None and reference[n][1] is not None),
            default=Decimal(0)))
    with (args.out/"per_size.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("mode", "n", "effective_side", "score", "reason"))
        for mode, values in measured.items():
            for n in SIZES:
                score, length, reason = values.get(n, (metric_v20.infeasible_score(n), None, "omitted/grid fallback"))
                writer.writerow((mode, n, length or grid_side(n), score, reason))
    passed = all(not v["rejected"] and (args.target is None or v["score"] < args.target)
                 for v in reports.values())
    report = {"filename": args.csv.name, "sha256": digest, "metric_version": metric_v20.METRIC_VERSION,
              "pandas_version": pd.__version__, "target": args.target, "passed": passed, "results": reports}
    rendered = json.dumps(report, indent=2)+"\n"
    (args.out/"receipt.json").write_text(rendered)
    print(rendered, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
