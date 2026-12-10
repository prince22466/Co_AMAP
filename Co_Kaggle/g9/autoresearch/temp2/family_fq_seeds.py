"""Keep the most promising transferred arm-and-grid layouts for FQ instead of discarding near misses."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.polish import decimal_rows, normalize, spans
from autoresearch.temp2.family_search import family
from autoresearch.temp2.search_gpu import save_candidates


def build(n, pose, donor, direction, seconds):
    family.set_limit(seconds)
    try:
        parsed = family.read_any(pose, donor)
        seed, _ = family.build(parsed, direction)
        if len(seed) != n:
            raise RuntimeError(f"Expected {n} squares from {donor}, got {len(seed)}")
        try:
            seed, _, _ = family.squeeze(seed, iters=28, fq=False, apart=0.03)
        except family.Unreadable:
            pass  # FQ can accept the raw start with its small overlaps.
        return normalize(seed), ""
    except family.Unreadable as exc:
        return None, str(exc)
    finally:
        family.set_limit(None)


def run(args):
    _, _, layouts = load_reference(args.baseline, args.report, args.sides)
    with args.trials.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if math.isfinite(float(r["new_side"]))]
    rows.sort(key=lambda r: (float(r["new_side"]) - float(r["old_side"])) / math.sqrt(int(r["n"])))
    chosen = {}
    for r in rows:
        chosen.setdefault(int(r["n"]), (int(r["donor"]), r["direction"], float(r["old_side"])))
        if len(chosen) == args.count:
            break

    args.output.mkdir(parents=True, exist_ok=False)
    packed = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "donor", "direction", "old_side", "seed_side", "details"))
        jobs = {pool.submit(build, n, np.asarray(layouts[d], dtype=float), d, step, args.seconds): n
                for n, (d, step, _) in chosen.items()}
        for result in as_completed(jobs):
            n = jobs[result]
            donor, direction, old = chosen[n]
            pose, details = result.result()
            side = math.inf
            if pose is not None:
                side = float(max(spans(pose)))
                packed[n] = list(decimal_rows(pose))
            writer.writerow((n, donor, direction, old, side, details))
            handle.flush()
    save_candidates(args.output / "shell_seeds.csv", packed)
    print(f"Prepared {len(packed)} transferred shell starts from {len(chosen)} trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
