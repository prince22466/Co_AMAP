"""Merge official v20 improvements into an explicitly verified baseline."""

import argparse
import csv
import json
import math
from pathlib import Path

from .geometry import HEADER, SIZES, bounds, grid_side, groups, side, write_rows
from .metric_v20 import METRIC_VERSION
from .score_official import file_hash, load_sides, score_from_lengths, verify_groups, write_sides


MIN_SIDE_GAIN = 1e-9


def load_reference(baseline, report_path, sides_path):
    report = json.loads(report_path.read_bytes())
    if report["official_metric_version"] != METRIC_VERSION or report["rejected"]:
        raise ValueError(f"{report_path}: baseline requires a complete v{METRIC_VERSION} verification")
    lengths = load_sides(sides_path)
    selections = dict(groups(baseline))
    if report["sha256"] != file_hash(baseline) or report["sides_sha256"] != file_hash(sides_path):
        raise ValueError("Baseline CSV or side table differs from its verification report")
    if {n for n in SIZES if lengths[n] is not None} != selections.keys():
        raise ValueError("Verified sides do not match the baseline CSV groups")
    if report["accepted"] != len(selections) or not math.isclose(
            score_from_lengths(lengths), report["official_metric_score"], rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Verified sides do not reconstruct the baseline report")
    return report, lengths, selections


def promising_groups(alternatives, lengths, selections):
    seen = set()
    for path in alternatives:
        for n, rows in groups(path):
            if rows == selections.get(n):
                continue
            previous = float(lengths[n]) if lengths[n] is not None else grid_side(n)
            estimate = side(bounds(tuple(map(float, row)) for row in rows))
            key = n, tuple(rows)
            if estimate < previous - MIN_SIDE_GAIN and key not in seen:
                seen.add(key)
                yield n, rows, path


def certify(baseline, baseline_report, baseline_sides, alternatives, output_dir, workers):
    reference, lengths, selections = load_reference(baseline, baseline_report, baseline_sides)
    output_dir.mkdir(parents=True, exist_ok=False)
    offers = list(promising_groups(alternatives, lengths, selections))
    checked = verify_groups([(n, rows) for n, rows, _ in offers], workers)
    changes = {}
    with (output_dir / "deltas.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "previous_side", "candidate_side", "selected", "input", "reason"))
        for (n, rows, source), (verified_n, _, exact, reason) in zip(offers, checked, strict=True):
            if n != verified_n:
                raise ValueError("Verified group does not match the offered size")
            previous = float(lengths[n]) if lengths[n] is not None else grid_side(n)
            selected = exact is not None and float(exact) < previous - MIN_SIDE_GAIN
            writer.writerow((n, previous, exact, selected, source, reason))
            if selected:
                selections[n] = rows
                lengths[n] = exact
                changes[n] = str(source)

    output = output_dir / "candidate.csv"
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for n, rows in sorted(selections.items()):
            write_rows(writer, n, rows)
    if dict(groups(output)) != selections:
        raise ValueError("Coordinates changed when the candidate CSV was written")
    sides_path = output_dir / "submission_details.csv"
    write_sides(sides_path, lengths)
    report = {
        "csv": str(output),
        "rows": sum(selections),
        "official_metric_version": METRIC_VERSION,
        "official_metric_score": score_from_lengths(lengths),
        "accepted": len(selections),
        "grid_fallback": len(SIZES) - len(selections),
        "rejected": [],
        "sha256": file_hash(output),
        "sides_sha256": file_hash(sides_path),
        "reference_sha256": reference["sha256"],
        "reference_official_score": reference["official_metric_score"],
        "checked_offers": len(offers),
        "changes": changes,
    }
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alternatives", nargs="*", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--baseline-sides", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    certify(args.baseline, args.baseline_report, args.baseline_sides, args.alternatives,
            args.output_dir, args.workers)
