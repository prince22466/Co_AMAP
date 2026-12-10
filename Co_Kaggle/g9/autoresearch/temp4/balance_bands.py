"""Compare balanced and random signed displacements of the n=367 tilted band."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import itertools
import json
import math
from pathlib import Path
import subprocess
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, certify, load_reference
from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, half_extent, pair_geometry
from autoresearch.common.score_official import verify
from autoresearch.temp2.insertion_relax import run_size
from autoresearch.temp2.search_gpu import recenter


ROOT = Path("autoresearch")
BASELINE = Path("submissions/submission_9.csv")
DATED = ROOT / "common/records/2026-12-09"
PREVIOUS = ROOT / "temp3/bottleneck_sweep"
N = 367
JOINTS = 8
STEPS = (0.045, 0.125)
MOTION_LIMIT = 0.55
WALL_CLEARANCE = 2e-8


def paths(vectors, signs):
    """Turn signed increments into displacements and pin both endpoints."""
    increments = signs[..., None] * vectors
    prefix = np.cumsum(increments, axis=-2)
    zeros = np.zeros((*prefix.shape[:-2], 1, 2))
    prefix = np.concatenate((zeros, prefix), axis=-2)
    knots = np.linspace(0, 1, len(vectors) + 1)[:, None]
    return prefix, prefix - knots * prefix[..., -1:, :]


def closest_feasible_band(donor, moving, present, target):
    """Project desired shifts onto the donor's fixed-angle contact constraints."""
    band = donor[moving]
    source = donor[present]
    active = moving[present]
    model = Contacts(source, MOTION_LIMIT)
    size = 2 * len(band)
    relevant = np.flatnonzero(active[model.i] | active[model.j])
    columns = np.flatnonzero(np.tile(active, 2))
    pairs = model.pair_constraints(relevant, model.axis[relevant])[:, columns]
    pairs = hstack((pairs, csc_matrix((pairs.shape[0], size))), format="csc")
    identity = eye(size, format="csc")
    constraints = vstack((pairs, hstack((identity, -identity)), hstack((-identity, -identity))), format="csc")
    centers = band[:, :2].T.ravel()
    extent = np.tile(half_extent(band[:, 2]), 2)
    lower = np.maximum(-MOTION_LIMIT, extent + WALL_CLEARANCE - centers)
    upper = np.minimum(MOTION_LIMIT, target - extent - WALL_CLEARANCE - centers)
    if np.any(lower > upper):
        raise ValueError("The donor band cannot reach the target walls")
    bounds = [*zip(lower, upper), *([(0, None)] * size)]
    cost = np.r_[np.zeros(size), np.ones(size)]

    def project(desired):
        wanted = desired.T.ravel()
        rhs = np.r_[model.room[relevant], wanted, -wanted]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            solution = linprog(cost, A_ub=constraints, b_ub=rhs, bounds=bounds, method="highs-ds",
                               options={"threads": 1, "primal_feasibility_tolerance": 1e-9})
        if not solution.success:
            raise RuntimeError(f"Fixed-angle band projection failed: {solution.message}")
        applied = solution.x[:size].reshape(2, len(band)).T
        layout = donor.copy()
        layout[moving, :2] += applied
        _, _, _, _, _, _, dot, _, support = pair_geometry(layout[present], 1.42)
        if np.any(np.max(np.abs(dot), axis=1) - support < 1e-10):
            raise RuntimeError("Band projection left an unseparated pair")
        return layout, float(np.linalg.norm(applied - desired, axis=1).max())

    return project


def interface_centers(donor, tilted):
    i, j, _, _, _, _, dot, _, support = pair_geometry(donor, 1.45)
    gap = np.max(np.abs(dot), axis=1) - support
    cross = (tilted[i] != tilted[j]) & (gap < 0.006)
    return (donor[i[cross], :2] + donor[j[cross], :2]) / 2


def build_seeds(donor, target, pairs_per_step, seed, output, preserve_rows, patch_radii=()):
    tilted = np.abs(donor[:, 2]) > 0.002
    band = donor[tilted]
    if len(band) < JOINTS:
        raise ValueError("The donor has too few tilted squares for this experiment")
    _, _, directions = np.linalg.svd(band[:, :2] - band[:, :2].mean(axis=0), full_matrices=False)
    direction = directions[0] * np.copysign(1, directions[0, 0])
    knots = np.linspace(0, 1, JOINTS + 1)
    patterns = np.array(list(itertools.product((-1, 1), repeat=JOINTS)))
    rng = np.random.default_rng(seed)
    seeds = {"control": (donor, None)}
    if patch_radii:
        centers = rng.permutation(interface_centers(donor, tilted))
        if not len(centers):
            raise ValueError("The donor has no tilted-to-upright interface contacts")
    else:
        moving = tilted
        present = np.ones(len(donor), dtype=bool) if preserve_rows else tilted
        project = closest_feasible_band(donor, moving, present, target)
    with ((output / "seeds.csv").open("x", encoding="utf-8", newline="") as seed_file,
          (output / "vectors.csv").open("x", encoding="utf-8", newline="") as vector_file):
        seed_writer = csv.writer(seed_file, lineterminator="\n")
        vector_writer = csv.writer(vector_file, lineterminator="\n")
        seed_writer.writerow(("seed", "pair", "arm", "step", "signs", "peak_prefix",
                              "peak_pinned", "peak_projected", "max_projection_correction",
                              "patch_x", "patch_y", "patch_radius", "released_upright"))
        seed_writer.writerow(("control", "", "control", 0, "", 0, 0, 0, 0, "", "", "", 0))
        vector_writer.writerow(("pair", "step", "joint", "dx", "dy"))
        for pair, step in enumerate(np.repeat(STEPS, pairs_per_step), 1):
            focus = None
            patch_info = ("", "", "", 0)
            if patch_radii:
                center = centers[(pair - 1) % len(centers)]
                distance = np.abs(donor[:, :2] - center).max(axis=1)
                minimum_radius = np.partition(distance[tilted], 2)[2] + 1e-8
                radius = max(patch_radii[(pair - 1) % len(patch_radii)], minimum_radius)
                inside = distance <= radius
                released = inside & ~tilted
                moving = inside & tilted
                project = closest_feasible_band(donor, moving, ~released, target)
                focus = (center, radius)
                patch_info = (*center, radius, int(released.sum()))
            longitudinal = donor[moving, :2] @ direction
            if np.ptp(longitudinal) < 1e-8:
                longitudinal = donor[moving, :2] @ np.array((-direction[1], direction[0]))
            positions = (longitudinal - longitudinal.min()) / np.ptp(longitudinal)
            angles = rng.uniform(-np.pi, np.pi, JOINTS)
            vectors = step * np.column_stack((np.cos(angles), np.sin(angles)))
            vector_writer.writerows((pair, step, j, x, y) for j, (x, y) in enumerate(vectors, 1))
            prefix, pinned = paths(vectors, patterns)
            raw_peak = np.linalg.norm(prefix, axis=-1).max(axis=-1)
            pinned_peak = np.linalg.norm(pinned, axis=-1).max(axis=-1)
            # Mirrored signings tie on drift. Use a random tie-break for the direction.
            leaders = np.flatnonzero(np.isclose(pinned_peak, pinned_peak.min(), rtol=0, atol=1e-12))
            choices = (("balanced", int(rng.choice(leaders))), ("random", int(rng.integers(len(patterns)))))
            for arm, index in choices:
                desired = np.column_stack([np.interp(positions, knots, values) for values in pinned[index].T])
                layout, correction = project(desired)
                name = f"{arm}_{pair:02d}"
                seeds[name] = (layout, focus)
                applied_peak = float(np.linalg.norm(layout[moving, :2] - donor[moving, :2], axis=1).max())
                signs = "".join("+" if value > 0 else "-" for value in patterns[index])
                seed_writer.writerow((name, pair, arm, step, signs, raw_peak[index], pinned_peak[index],
                                      applied_peak, correction, *patch_info))
    return seeds, int(tilted.sum())


def search(name, pose, focus, target, binary, library, output, starts):
    result = output / name
    result.mkdir()
    seed_path = result / "row_seed.txt"
    with seed_path.open("x", encoding="ascii") as file:
        file.write(f"{N} {target + 1e-6:.17g} {name} {len(pose)}\n")
        file.writelines(" ".join(row) + "\n" for row in decimal_rows(pose))
    with (result / "row.log").open("x", encoding="utf-8") as log:
        subprocess.run([str(binary), str(seed_path), str(result / "row_trials.csv"),
                        str(result / "row_full.csv"), str(result / "families"), "quick"],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    _, trials, _, candidate = run_size(N, pose, grid_side(N), target, library, starts, focus)
    with (result / "insertion_trials.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "start", "initial_loss", "warm_margin", "final_loss", "violation", "dilated_side"))
        writer.writerows(trials)
    save_candidates(result / "insertion_full.csv", {N: candidate} if candidate is not None else {})
    with (result / "row_trials.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 3 or not math.isclose(float(rows[0]["test_side"]), target, rel_tol=0, abs_tol=1e-10):
        raise RuntimeError("The first row trial must test the reported box")
    return (name, int(rows[0]["staggered_count"]), max(int(row["staggered_count"]) for row in rows),
            sum(int(row["plans"]) for row in rows), len(trials),
            min((row[-2] for row in trials), default=math.inf), min((row[-1] for row in trials), default=math.inf))


def run(args):
    receipt = DATED / "submission_9.json"
    sides = DATED / "submission_9_verified_sides.csv"
    reference, lengths, _ = load_reference(BASELINE, receipt, sides)
    before = float(lengths[N])
    with (DATED / "submission_9_frontier_gaps.csv").open(newline="", encoding="utf-8") as file:
        target = next(float(row["reported_frontier_side"]) for row in csv.DictReader(file) if int(row["n"]) == N)
    donor_rows = next(rows for n, rows in groups(PREVIOUS / "insertion_seeds.csv") if n == N - 1)
    _, _, verified_donor, reason = verify((N - 1, donor_rows))
    if verified_donor is None or float(verified_donor) > target:
        raise ValueError(f"Expected a verified one-short layout inside the reported box: {reason}")

    binary, library, output = (path.resolve() for path in (args.binary, args.library, args.output))
    subprocess.run([str(binary), "--check"], check=True)
    output.mkdir(parents=True, exist_ok=False)
    donor = recenter(np.asarray(donor_rows, dtype=float), target)
    if args.preserve_rows or args.patch_radii:
        buffered = add_clearance(donor)
        if buffered is None:
            raise RuntimeError("The donor could not be given pairwise clearance")
        donor = recenter(buffered, target)
    seeds, tilted = build_seeds(donor, target, args.pairs_per_step, args.seed, output, args.preserve_rows, args.patch_radii)
    outcomes = {}
    labels = ("count_at_reported_side", "best_row_count", "row_plans", "insertion_starts",
              "lowest_insertion_violation", "best_dilated_insertion_side")
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (output / "progress.csv").open("x", encoding="utf-8", newline="") as file):
        jobs = [pool.submit(search, name, pose, focus, target, binary, library, output, args.starts)
                for name, (pose, focus) in seeds.items()]
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", *labels))
        for index, job in enumerate(as_completed(jobs), 1):
            name, *outcome = job.result()
            outcomes[name] = outcome
            writer.writerow((name, *outcome))
            file.flush()
            if index == 1 or index % 8 == 0 or index == len(jobs) or outcome[0] >= N:
                print(f"{index}/{len(jobs)} starts finished, {name}: {outcome[0]} squares at the reported side, "
                      f"{outcome[4]:.6g} insertion violation", flush=True)

    checked = {}
    promising = []
    with (output / "v20_checks.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "stage", "verified_side", "reason"))
        for name in seeds:
            for stage in ("row", "insertion"):
                path = output / name / f"{stage}_full.csv"
                for n, rows in groups(path):
                    _, _, exact, reason = verify((n, rows))
                    writer.writerow((name, stage, exact, reason))
                    if exact is None:
                        continue
                    checked[name] = min(checked.get(name, math.inf), float(exact))
                    if float(exact) < before - MIN_SIDE_GAIN:
                        promising.append(path)

    score = reference["official_metric_score"]
    if promising:
        certified = output / "certified"
        certify(BASELINE, receipt, sides, promising, certified, 1)
        score = json.loads((certified / "result.json").read_bytes())["official_metric_score"]

    with (output / "results.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", *labels, "best_verified_full_count_side"))
        writer.writerows((name, *outcomes[name], checked.get(name, "")) for name in seeds)

    summary = {"n": N, "tilted_squares": tilted, "reported_side": target, "verified_donor_side": verified_donor,
               "incumbent_side": before, "reference_official_score": reference["official_metric_score"],
               "best_official_score": score, "reference_sha256": reference["sha256"], "seed": args.seed,
               "preserve_upright_contacts": args.preserve_rows, "patch_radii": args.patch_radii, "arms": {}}
    for arm in ("control", "balanced", "random"):
        names = [name for name in seeds if name == arm or name.startswith(f"{arm}_")]
        summary["arms"][arm] = {
            "seeds": len(names), "best_exact_box_count": max(outcomes[name][0] for name in names),
            "row_plans": sum(outcomes[name][2] for name in names),
            "insertion_starts": sum(outcomes[name][3] for name in names),
            "lowest_insertion_violation": min(outcomes[name][4] for name in names),
            "best_verified_full_count_side": min((checked[name] for name in names if name in checked), default=None),
        }
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "temp3/exchange.exe")
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--pairs-per-step", type=int, default=4)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=3672026)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preserve-rows", action="store_true", help="Keep the original upright rows clear during projection")
    mode.add_argument("--patch-radii", type=float, nargs="+", default=(),
                      help="Release upright contacts within patches around the strip interface")
    args = parser.parse_args()
    if min(args.pairs_per_step, args.starts, args.workers) < 1:
        parser.error("pairs per step, insertion starts, and workers must be positive")
    if any(not math.isfinite(radius) or radius < 1.5 for radius in args.patch_radii):
        parser.error("patch radii must be finite and at least 1.5")
    run(args)
