"""Use official v20 per-puzzle checks to update a previously verified CSV."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path

from profile_baselines import HEADER, SIZES, WORK, bounds, grid_side, groups, side
import metric_v20


def verify(job):
    n, rows = job
    metric_rows = [{"square_id": str(i), "x": x, "y": y, "angle": a}
                   for i, (x, y, a) in enumerate(rows)]
    return metric_v20.evaluate_single_puzzle(n, metric_rows)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score_from_lengths(lengths):
    return sum((float(lengths[n]) if lengths[n] else grid_side(n)) / math.sqrt(n) - 1
               for n in SIZES)


def main(args):
    baseline = WORK / "benchmark_merge.csv"
    info = json.loads(baseline.with_suffix(".json").read_bytes())
    if info["sha256"] != file_hash(baseline):
        raise ValueError(f"{baseline}: previously verified CSV has changed")
    verified = WORK / "official_benchmark_merge"
    official = json.loads((verified / "result.json").read_bytes())
    if official["rejected"] or official["official_metric_version"] != 20:
        raise ValueError("The reference needs complete verification with metric v20")
    with (verified / "submission_details.csv").open(newline="") as file:
        lengths = {int(row["n"]): row["L"] if float(row["L"]) > 0 else None
                   for row in csv.DictReader(file)}
    selections = dict(groups(baseline))
    if set(lengths) != set(SIZES) or {n for n in SIZES if lengths[n]} != selections.keys():
        raise ValueError("Official per-puzzle details differ from the reference CSV")
    if not math.isclose(score_from_lengths(lengths), official["official_metric_score"],
                        rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Official per-puzzle scores do not reconstruct the total")
    sources = {n: str(baseline) for n in selections}
    offers = []
    seen = set()
    for path in args.alternatives:
        for n, rows in groups(path):
            current_side = float(lengths[n]) if lengths[n] else grid_side(n)
            predicted = side(bounds(tuple(map(float, r)) for r in rows))
            if predicted < current_side - 1e-9 and (n, tuple(rows)) not in seen:
                offers.append((n, rows, path, predicted))
                seen.add((n, tuple(rows)))
    changes = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((n, rows) for n, rows, _, _ in offers)
        checked = list(pool.map(verify, jobs))
    with args.output.with_name(args.output.stem + "_deltas.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["n", "previous_side", "candidate_side", "selected", "input", "reason"])
        for (n, rows, source, _), (verified_n, _, exact, reason) in zip(offers, checked, strict=True):
            assert n == verified_n
            previous = float(lengths[n]) if lengths[n] else grid_side(n)
            wins = bool(exact and float(exact) < previous - 1e-9)
            writer.writerow([n, previous, exact, wins, str(source), reason])
            if wins:
                selections[n] = rows
                lengths[n] = exact
                changes[n] = str(source)
                sources[n] = str(source)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for n, rows in sorted(selections.items()):
            start = n * (n - 1) // 2
            writer.writerows((start + j, n, j, *row) for j, row in enumerate(rows))
    if dict(groups(args.output)) != selections:
        raise ValueError("CSV changed when written")
    details_path = args.output.with_name(args.output.stem + "_verified_sides.csv")
    with details_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["n", "L", "source"])
        writer.writerows((n, lengths[n] or 0, sources.get(n, "grid fallback")) for n in SIZES)
    score = score_from_lengths(lengths)
    report = {
        "official_metric_version": 20,
        "official_metric_score": score,
        "reference_official_score": official["official_metric_score"],
        "accepted": len(selections),
        "checked_offers": len(offers),
        "changes": changes,
        "sha256": file_hash(args.output),
        "meets_target": score < 22.05,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alternatives", type=Path, nargs="*")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=WORK / "best_candidate.csv")
    main(parser.parse_args())
