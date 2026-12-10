"""Compare featured Growing Packings coordinates with the exact current candidate."""

import csv
import math
from collections import defaultdict
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK))
from profile_baselines import HEADER, SUBMISSION_8, bounds, groups, side


def read_data(filename):
    poses = defaultdict(list)
    with (HERE / "rosswade" / filename).open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            key = int(row["n"]), row.get("stage", filename)
            if int(row["square_id"]) != len(poses[key]):
                raise ValueError(f"Unexpected tile index at {key}")
            poses[key].append(tuple(row[coord] for coord in ("x", "y", "angle")))
    return poses


def main():
    reference = {n: side(bounds(tuple(map(float, row)) for row in rows))
                 for n, rows in groups(SUBMISSION_8)}
    results = []
    winners = {}
    for filename in ("growing_improvements.csv", "transplant_example_202611.csv"):
        for (n, tag), rows in read_data(filename).items():
            if n != len(rows):
                raise ValueError(f"Wrong number of tiles at {tag}, {n}")
            length = side(bounds(tuple(map(float, row)) for row in rows))
            before = reference.get(n, math.ceil(math.sqrt(n)))
            results.append((n, tag, before, length))
            if length < winners.get(n, (before, None))[0] - 1e-9:
                winners[n] = length, rows
    with (HERE / "growing_audit.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "source", "best_side", "public_side"))
        writer.writerows(sorted(results))
    with (HERE / "growing_offers.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for n, (_, rows) in sorted(winners.items()):
            start = n * (n - 1) // 2
            writer.writerows((start + j, n, j, *row) for j, row in enumerate(rows))
    print(f"Audited {len(results)} layouts. {len(winners)} are shorter than the current candidate.")


if __name__ == "__main__":
    main()
