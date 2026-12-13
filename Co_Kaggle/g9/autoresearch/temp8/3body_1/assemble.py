"""Combine complete, verified layout offers without replacing any unrelated group."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path

from autoresearch.common.geometry import SIZES, grid_side, groups, save_candidates
from autoresearch.common.score_official import file_hash, load_sides, score_from_lengths
from autoresearch.temp4.tighten_roundtrip import evaluate_transports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("baseline_report", type=Path)
    parser.add_argument("baseline_sides", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("offers", type=Path, nargs="+")
    args = parser.parse_args()
    reference = json.loads(args.baseline_report.read_text())
    baseline_hash = file_hash(args.baseline)
    if (reference["official_metric_version"] != 20 or reference["sha256"] != baseline_hash
            or reference["sides_sha256"] != file_hash(args.baseline_sides) or reference["rejected"]):
        raise ValueError("Baseline CSV and pinned v20 receipts do not match or have rejected puzzles")
    current = load_sides(args.baseline_sides)
    original = dict(groups(args.baseline))
    if {n for n in SIZES if current[n] is not None} != original.keys():
        raise ValueError("Baseline sides leave an unexpected gap")
    threshold = {n: Decimal(current[n] or grid_side(n)) for n in SIZES}
    winners, trials = {}, []
    for path in args.offers:
        for n, rows in groups(path):
            checks = evaluate_transports(n, rows)
            best = min(threshold[n], winners[n][0]) if n in winners else threshold[n]
            valid = all(row["side"] is not None for row in checks.values())
            worst = max(Decimal(row["side"]) for row in checks.values()) if valid else Decimal("Infinity")
            record = {"n": n, "source": str(path), "checks": checks, "selected_at_check": worst < best}
            trials.append(record)
            if worst < best:
                winners[n] = (worst, rows, record)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    score = float(reference["official_metric_score"])
    report = {"baseline_sha256": baseline_hash, "baseline_score": score, "trials": trials,
              "accepted_count": len(winners), "stage": "group-checked; use transport_gate on full file"}
    if winners:
        path = args.output_dir/"submission_14.csv"
        expected = {**original, **{n: v[1] for n, v in winners.items()}}
        save_candidates(path, expected)
        if dict(groups(path)) != expected:
            raise ValueError("CSV serialization changed submitted coordinates")
        for n, (_, _, receipt) in winners.items():
            current[n] = receipt["checks"]["decimal"]["side"]
        report.update(filename=path.name, candidate_sha256=file_hash(path),
                      projected_decimal_score=score_from_lengths(current),
                      conservative_gain=math.fsum(float(threshold[n]-w[0])/math.sqrt(n)
                                                  for n, w in winners.items()))
    rendered = json.dumps(report, indent=2)+"\n"
    (args.output_dir/"assembly.json").write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
