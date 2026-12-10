"""Change the container aspect ratio and return to a square to release contacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.polish import GAIN_FLOOR, add_clearance, decimal_rows, normalize, spans, try_step
from autoresearch.temp2.search_gpu import save_candidates
from autoresearch.temp2.ssh.fq_search import read_pack


def cycle(n, source, pose, old, amplitude, alternate):
    start = add_clearance(normalize(pose))
    if start is None:
        raise ValueError(f"Invalid starting geometry for {source} at n={n}")
    current = start
    best = current
    extents = []
    rng = np.random.default_rng(51511 + n + round(1000 * amplitude))
    shape_steps = (0.32, 0.67, 1, 0.44, -0.37, 0) if alternate else (0.28, 0.6, 1, 0.67, 0.32, 0)
    for step, relative in enumerate(shape_steps):
        strain = amplitude * relative
        dimensions = (strain, -strain)
        current = try_step(normalize(current), 0.009 if step < 3 else 0.004,
                           rng if alternate and step in (2, 4) else None,
                           dimensions=dimensions, release_upright=True)
        extent = spans(current)
        extents.append(float(extent[0] - extent[1]))
        if max(extent) < max(spans(best)):
            best = current
    for trust in (0.003, 0.001):
        current = try_step(normalize(current), trust, release_upright=True)
    if max(spans(current)) < max(spans(best)):
        best = current
    best_side = float(max(spans(best)))
    row = (n, source, old, max(spans(start)), amplitude, alternate,
           max(map(abs, extents)), float(max(spans(current))), best_side)
    return row, list(decimal_rows(best)) if best_side < old - GAIN_FLOOR else None


def run(args):
    _, sides, layouts = load_reference(args.baseline, args.report, args.sides)
    sources = [(n, "baseline", np.asarray(layouts[n], dtype=float)) for n in args.sizes]
    for pack in args.packs:
        with pack.open(encoding="ascii") as handle:
            n = int(handle.readline().split()[0])
        sources.append((n, pack.stem, read_pack(pack, n)))

    args.output.mkdir(parents=True, exist_ok=False)
    lengths = {}
    winners = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "source", "old_side", "start_side", "strain", "alternate", "peak_aspect",
                         "end_side", "minimum_side"))
        jobs = [pool.submit(cycle, n, source, pose, float(sides[n]), sign * distance, alternate)
                for n, source, pose in sources for sign in (-1, 1)
                for distance, alternate in ((0.025, False), (0.075, True), (0.145, False), (0.21, True))]
        for index, result in enumerate(as_completed(jobs), 1):
            row, packing = result.result()
            n, _, old, *_, new = row
            writer.writerow(row)
            handle.flush()
            if packing is not None and new < lengths.get(n, old):
                lengths[n], winners[n] = new, packing
                save_candidates(args.output / "candidate.csv", winners)
                print(f"n={n} side {old:.12f} to {new:.12f}", flush=True)
            if index % 20 == 0:
                print(f"{index}/{len(jobs)} aspect cycles", flush=True)
    save_candidates(args.output / "candidate.csv", winners)
    print(f"Completed {len(jobs)} aspect cycles with {len(winners)} candidate groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--packs", nargs="*", type=Path, default=[])
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
