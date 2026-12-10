import csv
import math
from pathlib import Path


WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
SUBMISSION_8 = ROOT / "submissions" / "submission_8.csv"
SIZES = range(1, 1001)
HEADER = ["id", "n", "square_id", "x", "y", "angle"]


def groups(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        if next(reader) != HEADER:
            raise ValueError(f"{path}: wrong header")
        previous_id = -1
        n = 0
        rows = []
        for row in reader:
            index, size, square_id = map(int, row[:3])
            if size != n:
                if rows:
                    if len(rows) != n:
                        raise ValueError(f"{path}: incomplete puzzle {n}")
                    yield n, rows
                rows = []
                n = size
            if (not 1 <= size <= 1000 or index <= previous_id
                    or square_id != len(rows) or index != size * (size - 1) // 2 + square_id
                    or len(row) != 6):
                raise ValueError(f"{path}: unexpected row {row[:3]}")
            if not all(math.isfinite(float(value)) for value in row[3:]):
                raise ValueError(f"{path}: nonfinite row {index}")
            rows.append(tuple(row[3:]))
            previous_id = index
        if rows:
            if len(rows) != n:
                raise ValueError(f"{path}: incomplete puzzle {n}")
            yield n, rows


def grid_side(n):
    return 1 + math.isqrt(n - 1)


def bounds(rows):
    left = bottom = math.inf
    right = top = -math.inf
    for x, y, angle in rows:
        half = (abs(math.cos(angle)) + abs(math.sin(angle))) / 2
        left, right = min(left, x - half), max(right, x + half)
        bottom, top = min(bottom, y - half), max(top, y + half)
    return left, bottom, right, top


def side(bbox):
    left, bottom, right, top = bbox
    return max(right - left, top - bottom)


def score(sides):
    return math.fsum(sides.get(n, grid_side(n)) / math.sqrt(n) - 1 for n in SIZES)


if __name__ == "__main__":
    by_file = []
    for i in range(1, 8):
        sizes = {}
        for n, rows in groups(ROOT / "submissions" / f"submission_{i}.csv"):
            lengths = bounds(tuple(map(float, row)) for row in rows)
            sizes[n] = min(grid_side(n), side(lengths))
        by_file.append(sizes)
        print(f"submission_{i} groups={len(sizes)} geometry_only={score(sizes):.12f}")
    best = {n: min(b.get(n, grid_side(n)) for b in by_file) for n in SIZES}
    print(f"historical envelope geometry_only={score(best):.12f}")
    with (WORK / "baseline_sides.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["n", "fallback", *(f"s{i}" for i in range(1, 8)), "best"])
        for n in SIZES:
            writer.writerow([n, grid_side(n), *(s.get(n, "") for s in by_file), best[n]])
