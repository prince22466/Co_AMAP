"""Find shorter layouts by cropping complete squares from nearby incumbents."""
import argparse
import collections
import json
import math
from pathlib import Path
import subprocess
import tempfile

from autoresearch.common.geometry import bounds, grid_side, groups, save_candidates, side
from autoresearch.common.score_official import file_hash
from autoresearch.temp4.tighten_roundtrip import evaluate_transports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("scanner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--window", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    initial = dict(groups(args.baseline))
    old_side = {n: side(bounds(map(lambda q: tuple(map(float, q)), rows)))
                for n, rows in initial.items()}
    with tempfile.TemporaryFile(mode="w+") as stream:
        print(*(old_side.get(n, grid_side(n)) for n in range(1, 1001)), file=stream)
        for n, rows in initial.items():
            print(n, file=stream)
            for x, y, angle in map(lambda q: tuple(map(float, q)), rows):
                h = (abs(math.cos(angle)) + abs(math.sin(angle))) / 2
                print(x-h, x+h, y-h, y+h, file=stream)
        stream.seek(0)
        out = subprocess.run([str(args.scanner.resolve()), str(args.window)],
                             stdin=stream, text=True, capture_output=True, check=True).stdout
    offers = collections.defaultdict(list)
    for line in out.splitlines():
        m, n, *ids = map(int, line.split())
        rows = [initial[m][i] for i in ids]
        length = side(bounds(tuple(map(float, row)) for row in rows))
        offers[n].append((length, m, rows))
    accepted, changes = {}, []
    for n, candidates in sorted(offers.items()):
        previous = old_side.get(n, grid_side(n))
        for _, donor, rows in sorted(candidates)[:3]:
            checks = evaluate_transports(n, rows)
            if any(row["side"] is None for row in checks.values()):
                continue
            worst = max(float(row["side"]) for row in checks.values())
            if worst >= previous - 1e-8:
                continue
            accepted[n] = rows
            changes.append({"n": n, "donor": donor, "checks": checks,
                            "estimated_conservative_gain": (previous-worst)/math.sqrt(n)})
            break
    if accepted:
        save_candidates(args.output / "crop_groups.csv", accepted)
    report = {"baseline_sha256": file_hash(args.baseline), "window": args.window,
              "offers": len(out.splitlines()), "sizes_with_offers": len(offers),
              "changes": changes,
              "estimated_conservative_gain": math.fsum(r["estimated_conservative_gain"]
                                                      for r in changes)}
    print(json.dumps(report, indent=2))
    (args.output / "crop_receipt.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
