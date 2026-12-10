"""Compress validated rectangular compositions at two fixed box sizes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups
from autoresearch.common.polish import GAIN_FLOOR, add_clearance, decimal_rows, normalize, spans, try_step
from autoresearch.temp2.search_gpu import Pressure, save_candidates


WORK = Path(__file__).parent
LIBRARY = Path("autoresearch/temp1/pressure.dll").resolve()


def refine(n, source, old, mode):
    pressure = Pressure(LIBRARY)
    pose = normalize(source)
    start = max(spans(pose))
    if mode == "shear":
        rng = np.random.default_rng(413 + n)
        angle = rng.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        projection = (pose[:, :2] - np.mean(pose[:, :2], axis=0)) @ normal
        change = np.tanh(projection / 1.5)
        pose[:, :2] += 0.035 * change[:, None] * direction
        pose[:, 2] += 0.009 * change
        pose = pressure.repair(pose, max(old + 0.012, start + 0.004), 420)

    best_side = math.inf
    best = None
    for margin, iterations in ((0.006, 950), (0.001, 1500)):
        pose = pressure.repair(pose, old - margin, iterations)
        safe = add_clearance(normalize(pose))
        if safe is None:
            continue
        side = float(max(spans(safe)))
        if side < best_side:
            best_side, best = side, safe
    if best is not None and best_side < old + 0.008:
        for trust in (0, 0.003):
            best = try_step(normalize(best), trust)
        best_side = float(max(spans(best)))
    rows = list(decimal_rows(best)) if best_side < old - GAIN_FLOOR else None
    return (n, mode, old, start, best_side), rows


def run():
    output = WORK / "pressure"
    output.mkdir()
    poses = dict(groups(WORK / "warm_seeds.csv"))
    with (WORK / "warm_distinctness.csv").open(newline="") as handle:
        choices = sorted(csv.DictReader(handle), key=lambda row: float(row["excess_side"]))
    candidates = {}
    sides = {}
    with ((output / "trials.csv").open("w", newline="") as handle,
          ProcessPoolExecutor(max_workers=4) as pool):
        writer = csv.writer(handle)
        writer.writerow(("n", "mode", "old_side", "seed_side", "new_side"))
        jobs = []
        for row in choices[:24]:
            n = int(row["n"])
            pose = np.asarray(poses[n], dtype=float)
            for mode in ("direct", "shear"):
                jobs.append(pool.submit(refine, n, pose, float(row["old_side"]), mode))
        for result in as_completed(jobs):
            row, packing = result.result()
            writer.writerow(row)
            handle.flush()
            n, mode, _, _, side = row
            if packing is not None and side < sides.get(n, math.inf):
                sides[n], candidates[n] = side, packing
                save_candidates(output / "candidate.csv", candidates)
                print(f"n={n} {mode} offered {side:.12f}", flush=True)
    save_candidates(output / "candidate.csv", candidates)
    print(f"Completed {len(jobs)} starts with {len(candidates)} floating-point offers", flush=True)


if __name__ == "__main__":
    run()
