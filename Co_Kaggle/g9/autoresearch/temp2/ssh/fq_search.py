"""Quench new square-packing starts with Evan Daniel's MIT-licensed FQ solver."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from autoresearch.common.geometry import grid_side, groups
from autoresearch.common.polish import GAIN_FLOOR, add_clearance, decimal_rows, normalize, spans
from autoresearch.common.score_official import load_sides
from autoresearch.temp2.search_gpu import save_candidates


MODES = {
    "quench": (),
    "kick": ("--kick", "0.017"),
    "round": ("--round-r0", "0.026", "--round-compress", "--round-steps", "8",
              "--round-maxit", "400", "--hold-f", "1.0006", "--round-kick", "0.0007"),
    "shrink": ("--shrink", "--d0", "0.007", "--dmin", "0.00008", "--hops", "3",
               "--hop-k", "10", "--hop-sigma", "0.021"),
    "soft": ("--soft-a0", "0.072", "--soft-compress", "--soft-steps", "7", "--soft-kick", "0.0011",
             "--hold-f", "1.0005"),
}


def write_pack(path, rows):
    pose = normalize(np.asarray(rows, dtype=float))
    n = len(pose)
    length = max(spans(pose)) + 1e-10
    pose[:, 2] = np.rad2deg(pose[:, 2])
    with path.open("w", encoding="ascii") as handle:
        handle.write(f"{n} {length:.16g}\n")
        np.savetxt(handle, pose, fmt="%.16g")
    return length


def read_pack(path, n):
    with path.open(encoding="ascii") as handle:
        count, _ = handle.readline().split()
        rows = np.loadtxt(handle, ndmin=2)
    if int(count) != n or rows.shape != (n, 3) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: malformed output for n={n}")
    rows[:, 2] = np.deg2rad(rows[:, 2])
    return rows


def quench(binary, working, job, seconds, quick_polish):
    n, source, start, mode, old, initial = job
    out = working / f"{source}-{n}-{mode}.pack"
    clock = time.perf_counter()
    polish = ("--flip-top", "0", "--pit", "28") if quick_polish else ("--flip-top", "24", "--pit", "180")
    args = [str(binary), "quench", "--in", str(start), "--out", str(out), "--loosen", "1.0",
            "--deadline", str(seconds), "--seed", str(78113 + n), *polish, *MODES[mode]]
    if quick_polish:
        args.extend(("--outer", "28"))
    with out.with_suffix(".log").open("w", encoding="utf-8") as log:
        try:
            code = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=seconds + (9 if quick_polish else 4)).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    new = math.inf
    saved = None
    if code == 0 and out.is_file():
        pose = add_clearance(normalize(read_pack(out, n)))
        if pose is not None:
            new = float(max(spans(pose)))
            if new < old - GAIN_FLOOR:
                saved = list(decimal_rows(pose))
    elapsed = time.perf_counter() - clock
    return (n, source, mode, old, initial, new, code, elapsed), saved


def run(args):
    lengths = load_sides(args.sides)
    args.out.mkdir(parents=True, exist_ok=False)
    working = args.out / "packs"
    working.mkdir()
    jobs = []
    for path in args.seeds:
        source = path.stem
        for n, rows in groups(path):
            old = float(lengths[n]) if lengths[n] else grid_side(n)
            start = working / f"{source}-{n}-input.pack"
            initial = write_pack(start, rows)
            jobs.extend((n, source, start, mode, old, initial) for mode in args.modes)
    print(f"FQ running {len(jobs)} starts on {args.workers} workers", flush=True)
    best = {}
    candidates = {}
    with ((args.out / "trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "source", "mode", "old_side", "start_side", "new_side", "exit", "seconds"))
        pending = [pool.submit(quench, args.binary, working, job, args.seconds, args.quick_polish) for job in jobs]
        for index, result in enumerate(as_completed(pending), 1):
            report, rows = result.result()
            writer.writerow(report)
            handle.flush()
            n, source, mode, old, _, new, _, _ = report
            if rows is not None and new < best.get(n, old):
                best[n], candidates[n] = new, rows
                save_candidates(args.out / "candidate.csv", candidates)
                print(f"n={n} {source} {mode} side {old:.12f} to {new:.12f}", flush=True)
            if index % 20 == 0:
                print(f"FQ completed {index}/{len(jobs)} starts", flush=True)
    save_candidates(args.out / "candidate.csv", candidates)
    print(f"FQ completed {len(jobs)} starts with {len(candidates)} candidate groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sides", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=18)
    parser.add_argument("--quick-polish", action="store_true", help="Use fewer polishing LPs on large puzzles")
    parser.add_argument("--modes", choices=tuple(MODES), nargs="+", default=("quench", "kick", "round"))
    parser.add_argument("seeds", type=Path, nargs="+")
    run(parser.parse_args())
