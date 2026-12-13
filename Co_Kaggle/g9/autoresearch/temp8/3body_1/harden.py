"""Add roundoff clearance to precisely the groups rejected by a transport check."""
import argparse
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.score_official import file_hash


def expand(rows, relative):
    # A common center dilation leaves unit tile dimensions and angles unchanged.
    # It increases clearance along an already-separating axis. Anchor near zero
    # to avoid magnifying a large irrelevant translation on float serialization.
    with localcontext() as ctx:
        ctx.prec = 60
        xy = [(Decimal(x), Decimal(y)) for x, y, _ in rows]
        x0, y0 = (sum(axis)/len(xy) for axis in zip(*xy, strict=True))
        scale = 1+relative
        return [(str((x-x0)*scale), str((y-y0)*scale), row[2])
                for (x, y), row in zip(xy, rows, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("transport_receipt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--relative-clearance", type=Decimal, default=Decimal("1e-10"))
    args = parser.parse_args()
    digest = file_hash(args.baseline)
    r = json.loads(args.transport_receipt.read_text())
    if (r["sha256"] != digest or r["metric_version"] != 20 or r["results"]["decimal"]["rejected"]
            or "default" not in r["results"]):
        raise ValueError("Require a matching, clean v20 baseline and the default-parser audit")
    if not Decimal(0) < args.relative_clearance <= Decimal("1e-6"):
        raise ValueError("Clearance must be positive and at most one part per million")
    rejected = {int(n) for mode, info in r["results"].items() if mode != "decimal" for n in info["rejected"]}
    original = dict(groups(args.baseline))
    if not rejected or not rejected <= original.keys() or args.out.exists():
        raise ValueError("Expected known rejected groups and a fresh output")
    repaired = {n: expand(rows, args.relative_clearance) if n in rejected else rows
                for n, rows in original.items()}
    save_candidates(args.out, repaired)
    if dict(groups(args.out)) != repaired:
        raise ValueError("Hardening changed the CSV contract")
    def largest_center_span(n):
        axes = zip(*(tuple(map(Decimal, row[:2])) for row in original[n]), strict=True)
        return max(max(v)-min(v) for v in axes)

    print(json.dumps({"input_sha256": digest, "candidate_sha256": file_hash(args.out),
                      "changed_groups": sorted(rejected), "clearance": str(args.relative_clearance),
                      "score_increase_upper_bound": float(args.relative_clearance) * math.fsum(
                          float(largest_center_span(n))/math.sqrt(n) for n in rejected)}, indent=2))


if __name__ == "__main__":
    main()
