"""Rebuild the closest size-730 composition from the pressure and IPM pass."""

from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans, try_step
from autoresearch.temp2.search_gpu import Pressure, save_candidates


def run():
    work = Path(__file__).parent
    n = 730
    old = 27.51183913405739
    seed = dict(groups(work / "warm_seeds.csv"))[n]
    pressure = Pressure(Path("autoresearch/temp1/pressure.dll").resolve())
    pose = normalize(np.asarray(seed, dtype=float))
    for margin in (0.004, 0.0003):
        pose = pressure.repair(pose, old - margin, 1900)
    pose = add_clearance(normalize(pose))
    if pose is None:
        raise RuntimeError("Pressure repair could not reconstruct the size-730 seed")
    for trust in (0, 0.008, 0.004, 0.0015, 0.0004):
        pose = try_step(normalize(pose), trust, method="highs-ipm", release_upright=True)
    save_candidates(work / "n730_refined_seed.csv", {n: list(decimal_rows(pose))})
    print(f"n={n} refined side {max(spans(pose)):.12f}")


if __name__ == "__main__":
    run()
