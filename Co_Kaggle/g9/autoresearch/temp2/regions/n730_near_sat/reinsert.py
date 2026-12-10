"""Reinsert the square that released the size-730 donor, with local contact changes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, normalize, spans, try_step
from autoresearch.temp2.refill_seeds import refine_insertion
from autoresearch.temp2.search_gpu import Pressure, recenter, save_candidates


WORK = Path(__file__).parent
OLD_SIDE = 27.51183913405739
TARGET = 27.50908


def run(job):
    index, donor, tile = job
    native = Pressure(Path("autoresearch/temp1/pressure.dll").resolve())
    rng = np.random.default_rng(3492 + index)
    pose = np.vstack((recenter(donor, TARGET), tile))
    snapshots = [pose]
    for length, iterations in ((OLD_SIDE + 0.008, 420), (OLD_SIDE - 0.001, 600), (TARGET, 920)):
        pose = native.repair(recenter(pose, length), length, iterations)
        snapshots.append(pose)

    best = None
    side = math.inf
    for stage, rough in enumerate(snapshots):
        rough = normalize(rough)
        legal = add_clearance(rough)
        delta = linear_step(rough, 0.003, rng if index else None, release_upright=True)
        if delta is not None:
            fitted = add_clearance(normalize(rough + delta))
            if fitted is not None and (legal is None or max(spans(fitted)) < max(spans(legal))):
                legal = fitted
        if legal is None:
            continue
        if max(spans(legal)) < OLD_SIDE + 0.012:
            legal = try_step(normalize(legal), 0.0015, release_upright=True)
        length = float(max(spans(legal)))
        if length < side:
            side = length
            best = (stage, legal)
    return index, side, best


def main():
    seed = WORK / "n730_106"
    donor = np.asarray(dict(groups(seed / "donor.csv"))[729], dtype=float)
    with (seed / "placements.csv").open(encoding="utf-8", newline="") as handle:
        record = next(csv.DictReader(handle))
    initial = np.array([float(record[k]) for k in ("x", "y", "angle")])
    _, centered = refine_insertion(recenter(donor, TARGET), initial, TARGET)
    offsets = [(0., 0., 0.), (0, 0, 0.023), (0, 0, -0.023),
               (0.025, 0., 0.), (-0.025, 0., 0.), (0., 0.029, 0.), (0., -0.029, 0.)]
    best_side = OLD_SIDE
    with ((WORK / "reinsert_trials.csv").open("w", encoding="utf-8", newline="") as handle,
          ProcessPoolExecutor(max_workers=2) as pool):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("n", "start", "old_side", "test_side", "best_side", "stage"))
        jobs = [pool.submit(run, (index, donor, centered + delta)) for index, delta in enumerate(offsets)]
        candidates = {}
        for result in as_completed(jobs):
            index, side, packed = result.result()
            writer.writerow((730, index, OLD_SIDE, TARGET, side, packed[0] if packed is not None else -1))
            handle.flush()
            if packed is not None and side < best_side - 1e-8:
                best_side = side
                candidates[730] = list(decimal_rows(packed[1]))
    save_candidates(WORK / "reinsert_candidate.csv", candidates)
    print(f"n=730 best {best_side:.12f}, improvements {len(candidates)}", flush=True)


if __name__ == "__main__":
    main()
