"""Fit n=367 to a fixed box using elastic contact constraints and local restarts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, load_reference
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, normalize, spans
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, ROOT


WORK = ROOT / "temp4/n367_100m/run"
TARGET = 19.68
REGION = np.array([1.7, 2.8])


def sources(incumbent, args):
    yield "incumbent", incumbent
    with (WORK / "finalists.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with np.load(WORK / "finalist_starts.npz") as packed:
        indexes = {label: i for i, label in enumerate(packed["labels"])}
        for row in sorted(rows, key=lambda row: float(row["lowest_reported_box_violation"]))[:args.from_screen]:
            yield f"screen_{row['seed']}", packed["poses"][indexes[row["seed"]]]
    with (WORK / "v20_checks.csv").open(newline="", encoding="utf-8") as file:
        valid = [row for row in csv.DictReader(file) if row["verified_side"] and row["source"].startswith("full_")]
    for row in sorted(valid, key=lambda row: float(row["verified_side"]))[:args.from_certified]:
        path = WORK / row["source"]
        yield path.stem, np.asarray(dict(groups(path))[N], dtype=float)
    for path in args.extra:
        for n, rows in groups(path):
            if n == N:
                yield f"extra_{path.as_posix()}", np.asarray(rows, dtype=float)


def perturb(pose, index, rng):
    if index == 0:
        return pose
    center = REGION + rng.uniform(-0.75, 0.75, 2)
    delta = pose[:, :2] - center
    patch = np.exp(-0.5 * ((delta / [1.65, 2.6]) ** 2).sum(axis=1))
    steered = pose.copy()
    if index % 3 == 0:
        angle = rng.uniform(-0.23, 0.23) * patch
        c, s = np.cos(angle), np.sin(angle)
        dx, dy = delta.T
        steered[:, :2] = center + np.column_stack((c * dx - s * dy, s * dx + c * dy))
        steered[:, 2] += angle
    elif index % 3 == 1:
        steer = patch * np.tanh(delta[:, 1] / 0.65)
        steered[:, 0] += rng.uniform(-0.25, 0.25) * steer
        steered[:, 2] += rng.uniform(-0.2, 0.2) * patch * np.tanh(delta[:, 0] / 0.65)
    else:
        steer = patch * np.tanh(delta[:, 0] / 0.65)
        steered[:, 1] += rng.uniform(-0.25, 0.25) * steer
        steered[:, 2] += rng.uniform(-0.2, 0.2) * patch * np.tanh(delta[:, 1] / 0.65)
    return steered


def evaluate(native, pose, box):
    centered = recenter(pose, box)
    loss, _, maximum = native.objective(centered.ravel(), len(centered), box)
    return centered, (maximum, loss)


def fit(library, name, pose, variant, seed, rounds):
    native = Pressure(library)
    rng = np.random.default_rng(seed)
    pose = perturb(recenter(pose, TARGET), variant, rng)
    wide = float(max(spans(pose)))
    if wide > TARGET + 0.02:
        # Keep the new contacts while closing a larger feasible junction.
        pitch = (0.008, 0.014, 0.021)[variant % 3]
        stages = math.ceil((wide - TARGET) / pitch)
        for box in np.linspace(wide, TARGET, stages + 1)[1:-1]:
            pose = native.repair(pose, box, 425)
    elif variant:
        pose = native.repair(pose, TARGET + (0.008, 0.027, 0.065)[variant % 3], 330)
    pose = native.repair(pose, TARGET, 850)
    pose, key = evaluate(native, pose, TARGET)
    initial = key[0]
    best_side = math.inf
    best = None
    tested = 0
    for shift_trust, angle_trust in ((0.060, 0.024), (0.025, 0.012), (0.009, 0.004), (0.0025, 0.0015)):
        stale = 0
        for k in range(rounds):
            if key[0] < 2e-8:
                break
            tested += 1
            faces = rng if k % 3 == 2 else None
            step = linear_step(pose, angle_trust, faces, release_upright=True, method="highs-ipm",
                               position_trust=shift_trust, fixed_side=TARGET, face_window=(REGION, 4.0))
            improved = False
            if step is not None:
                for fraction in (1, 0.6, 0.32, 0.15):
                    proposal, new_key = evaluate(native, pose + fraction * step, TARGET)
                    if new_key < key:
                        pose, key = proposal, new_key
                        improved = True
                        break
            if not improved:
                stale += 1
                if stale >= 3:
                    break
            else:
                stale = 0
        safe = add_clearance(pose)
        if safe is not None and max(spans(safe)) < best_side:
            best_side, best = float(max(spans(safe))), safe
        if best_side <= TARGET:
            break
    return (name, variant, initial, key[0], key[1], tested, best_side), best, pose


def run(args):
    _, lengths, layouts = load_reference(BASELINE, DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv")
    before = float(lengths[N])
    incumbent = np.asarray(layouts[N], dtype=float)
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = args.output / "verified_candidates"
    candidates.mkdir()
    seeds = list(sources(incumbent, args))
    library = args.library.resolve()
    count = len(seeds) * args.variants
    best_pressure = math.inf
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "trials.csv").open("x", encoding="utf-8", newline="") as file):
        queued = {pool.submit(fit, library, name, pose, variant, 367680 + i * 811 + variant, args.rounds): job
                  for job, (i, (name, pose), variant) in enumerate(
                      (i, source, variant)
                      for variant in range(args.variants)
                      for i, source in enumerate(seeds)
                  )}
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "variant", "initial_violation", "final_violation", "loss",
                         "lp_trials", "clearance_side", "verified_side", "reason"))
        for completed, future in enumerate(as_completed(queued), 1):
            row, feasible, pressure = future.result()
            name, variant, _, violation, _, _, side = row
            if violation < best_pressure:
                best_pressure = violation
                np.save(args.output / "closest_pressure.npy", pressure)
                print(f"{name} variant {variant}: lowest violation {violation:.8g}", flush=True)
            exact = None
            reason = ""
            if feasible is not None and side < before - MIN_SIDE_GAIN:
                rows = list(decimal_rows(feasible))
                _, _, exact, reason = verify((N, rows))
                if exact is not None and float(exact) < before - MIN_SIDE_GAIN:
                    save_candidates(candidates / f"trial_{queued[future]:04d}.csv", {N: rows})
                    print(f"{name} variant {variant}: v20 side {exact}", flush=True)
            writer.writerow((*row, exact, reason))
            file.flush()
            if exact is not None and float(exact) <= TARGET:
                for pending in queued:
                    pending.cancel()
                break
            if completed % 8 == 0 or completed == count:
                print(f"Elastic LP refits: {completed}/{count}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--extra", type=Path, nargs="*", default=())
    parser.add_argument("--from-screen", type=int, default=8)
    parser.add_argument("--from-certified", type=int, default=8)
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if min(args.variants, args.rounds, args.workers) < 1:
        parser.error("variants, rounds and workers must be positive")
    run(args)
