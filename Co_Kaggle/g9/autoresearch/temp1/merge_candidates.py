"""Assemble the shortest candidate per puzzle and record its input provenance."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from profile_baselines import HEADER, ROOT, SIZES, WORK, bounds, grid_side, groups, score, side


def merge(base, alternatives, output):
    sizes = {n: grid_side(n) for n in SIZES}
    selections = {}
    changes = []
    for path in (base, *alternatives):
        used = 0
        before = score(sizes)
        for n, rows in groups(path):
            length = side(bounds(tuple(map(float, row)) for row in rows))
            if length < sizes[n] - 1e-9:
                used += 1
                selections[n] = (path, rows)
                sizes[n] = length
        changes.append({"file": str(path), "selected_on_read": used,
                        "geometry_score": score(sizes), "geometry_gain": before - score(sizes)})
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for n, (_, rows) in sorted(selections.items()):
            start = n * (n - 1) // 2
            writer.writerows((start + j, n, j, *row) for j, row in enumerate(rows))
    with output.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256")
    report = {
        "geometry_score": score(sizes),
        "rows": sum(selections),
        "submitted_sizes": len(selections),
        "inputs": changes,
        "sha256": digest.hexdigest(),
    }
    with output.with_name(output.stem + "_sources.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["n", "side", "score", "input"])
        for n in SIZES:
            path = selections[n][0] if n in selections else "grid fallback"
            writer.writerow([n, sizes[n], sizes[n] / math.sqrt(n) - 1, path])
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alternatives", type=Path, nargs="*")
    parser.add_argument("--base", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--output", type=Path, default=WORK / "best_candidate.csv")
    args = parser.parse_args()
    merge(args.base, args.alternatives, args.output)
