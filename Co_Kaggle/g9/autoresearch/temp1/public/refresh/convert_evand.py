"""Convert the pinned December 5 rational witnesses to Kaggle group rows."""

import csv
import json
import math
import re
from fractions import Fraction
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
DILATION = Fraction(10**12 + 2, 10**12)


def coordinates(filename, checksum):
    raw = filename.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch: {filename.name}")
    lines = [line.split() for line in raw.decode().splitlines()
             if line and not line.startswith("#")]
    n = int(lines[0][0])
    half_side = Fraction(lines[0][1]) / 2
    rows = [tuple(map(Fraction, row)) for row in lines[1:]]
    if len(rows) != n:
        raise ValueError(f"Wrong tile count: {filename.name}")
    return n, [(float((x - half_side) * DILATION), float((y - half_side) * DILATION),
                2 * math.atan(t)) for x, y, t in rows]


def main():
    issue = json.loads((HERE / "evand_1135.json").read_text(encoding="utf-8"))
    sources = re.findall(r"\| `(s\d+_1204\.cert)`[^\r\n]*?`([0-9a-f]{64})`", issue["body"])
    if len(sources) != 8:
        raise ValueError("Expected eight public certificates")
    with (HERE / "evand_exact.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("id", "n", "square_id", "x", "y", "angle"))
        for filename, checksum in sources:
            n, rows = coordinates(HERE / filename, checksum)
            start = n * (n - 1) // 2
            writer.writerows((start + j, n, j, *row) for j, row in enumerate(rows))


if __name__ == "__main__":
    main()
