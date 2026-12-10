"""Spend fixed row-search and insertion budgets on n=367 interface patches."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from autoresearch.common.certify_deltas import certify, load_reference, promising_groups
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, normalize, pair_geometry, spans, try_step
from autoresearch.common.score_official import verify
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, PREVIOUS, ROOT, build_seeds


PATCH_RADII = (2.45, 3.25, 4.1, 4.85)
SCREEN_BLOCK = 25
SCREEN_ITERATIONS = (75, 135)
WARM_MARGINS = (0.03, 0.08, 0.16, 0.24)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def make_bank(output, incumbent, target, pairs_per_step):
    donor = dict(groups(PREVIOUS / "insertion_seeds.csv"))[N - 1]
    original = np.asarray(donor, dtype=float)
    _, _, donor_side, reason = verify((N - 1, donor))
    if donor_side is None or float(donor_side) > target:
        raise ValueError(f"Donor should fit the target box: {reason}")
    incumbent = normalize(incumbent)
    tilted = np.abs(incumbent[:, 2]) > 0.15
    i, j, _, _, _, _, dot, _, support = pair_geometry(incumbent, 1.45)
    cross = (tilted[i] != tilted[j]) & (np.max(np.abs(dot), axis=1) - support < 0.006)
    interface = np.unique(np.r_[i[cross], j[cross]])
    endpoints = [int(interface[incumbent[interface, 0].argmin()]), int(interface[incumbent[interface, 0].argmax()])]
    parents = [("predecessor", original), *((f"ejected_{i}", np.delete(incumbent, i, axis=0)) for i in endpoints)]
    rng = np.random.default_rng(20261209367)
    unique = set()
    bank = []
    for label, parent in parents:
        directory = output / label
        directory.mkdir()
        buffered = add_clearance(normalize(parent))
        if buffered is None:
            raise RuntimeError(f"Could not add clearance to {label}")
        projection_box = max(target, float(max(spans(buffered))) + 0.0006)
        seeds, _ = build_seeds(recenter(buffered, projection_box), projection_box, pairs_per_step,
                               int(rng.integers(1, 2**31)), directory, False, PATCH_RADII)
        for name, (pose, focus) in seeds.items():
            fingerprint = signature(pose)
            if fingerprint in unique:
                continue
            unique.add(fingerprint)
            bank.append((f"{label}_{name}", label, pose, focus, projection_box))
    bank = [bank[i] for i in rng.permutation(len(bank))]
    with (output / "bank.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "parent", "patch_x", "patch_y", "patch_radius", "projection_box"))
        for name, label, _, focus, projection_box in bank:
            patch = (*focus[0], focus[1]) if focus is not None else ("", "", "")
            writer.writerow((name, label, *patch, projection_box))
    return bank, donor_side


def row_job(binary, output, name, pose, box):
    directory = output / name
    directory.mkdir()
    input_path = directory / "seed.txt"
    with input_path.open("x", encoding="ascii") as file:
        file.write(f"{N} {box + 1e-6:.17g} {name} {len(pose)}\n")
        file.writelines(" ".join(row) + "\n" for row in decimal_rows(pose))
    trials = directory / "trials.csv"
    full = directory / "full.csv"
    with (directory / "run.log").open("x", encoding="utf-8") as file:
        subprocess.run([str(binary), str(input_path), str(trials), str(full), str(directory / "families")],
                       check=True, stdout=file, stderr=subprocess.STDOUT)
    tests = read_csv(trials)
    if len(tests) != 3 or not math.isclose(float(tests[0]["test_side"]), box, rel_tol=0, abs_tol=1e-10):
        raise RuntimeError("The row runner did not evaluate its requested first box")
    return name, tests, full


def screen(library, name, label, original, focus, box, count):
    pressure = Pressure(library)
    donor = recenter(original, box)
    if focus is not None:
        center, radius = focus
        focus = (center + donor[0, :2] - original[0, :2], radius)
    entries = []
    best = None
    best_key = (math.inf, math.inf)
    for index, (initial, pose) in enumerate(insertions(donor, box, count, focus=focus, spacing=0.235)):
        coordinates = tuple(pose[-1])
        warm = WARM_MARGINS[index % len(WARM_MARGINS)]
        pose = pressure.repair(pose, box + warm, SCREEN_ITERATIONS[0])
        pose = pressure.repair(pose, box, SCREEN_ITERATIONS[1])
        loss, _, violation = pressure.objective(recenter(pose, box).ravel(), N, box)
        entries.append((name, label, index, box, *coordinates, initial, warm, loss, violation))
        if (violation, loss) < best_key:
            best_key = (violation, loss)
            best = (name, label, box, violation, loss, pose)
    return entries, best


def progress(output, evals, attempts, row_starts, insertion_batches, start):
    result = {"row_evaluations": evals, "insertion_attempts": attempts, "row_starts": row_starts,
              "insertion_batches": insertion_batches, "elapsed_seconds": round(perf_counter() - start, 1)}
    pending = output / "progress.tmp"
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "progress.json")
    return result


def run_budgets(args, bank, target, before):
    pending = {}
    next_row = next_insert = 0
    evals = attempts = row_starts = insertion_batches = 0
    reserved_row = reserved_insert = 0
    leaders = []
    complete = []
    start = perf_counter()
    next_message = start + 35
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "row_trials.csv").open("x", newline="", encoding="utf-8") as row_file,
          (args.output / "insertion_trials.csv").open("x", newline="", encoding="utf-8") as insertion_file):
        row_writer = None
        insertion_writer = csv.writer(insertion_file, lineterminator="\n")
        insertion_writer.writerow(("seed", "parent", "start", "box", "x", "y", "angle", "initial_loss",
                                   "warm_margin", "final_loss", "violation"))
        while evals < args.row_budget or attempts < args.attempts or pending:
            while len(pending) < args.workers:
                row_needed = evals < args.row_budget and (evals + reserved_row < args.row_budget or not reserved_row)
                insert_needed = attempts + reserved_insert < args.attempts
                if not row_needed and not insert_needed:
                    break
                use_row = row_needed and (not insert_needed or evals / args.row_budget <= attempts / args.attempts)
                if use_row:
                    index = next_row
                    next_row += 1
                else:
                    index = next_insert
                    next_insert += 1
                cycle, index = divmod(index, len(bank))
                name, label, pose, focus, _ = bank[index]
                name = f"{name}_pass{cycle}"
                # Alternate boxes and move a repeated donor to a fresh offset.
                base_box = target if index % 3 != 1 else before - 0.00012
                box = base_box - cycle * 0.00043
                if use_row:
                    estimate = math.ceil(evals / row_starts) if row_starts else 245106
                    future = pool.submit(row_job, args.binary, args.output / "rows", name, pose, box)
                    pending[future] = ("row", estimate)
                    reserved_row += estimate
                else:
                    count = min(SCREEN_BLOCK, args.attempts - attempts - reserved_insert)
                    future = pool.submit(screen, args.library, name, label, pose, focus, box, count)
                    pending[future] = ("insert", count)
                    reserved_insert += count
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                kind, reserved = pending.pop(future)
                if kind == "row":
                    reserved_row -= reserved
                    _, tests, path = future.result()
                    if row_writer is None:
                        row_writer = csv.DictWriter(row_file, fieldnames=tests[0], lineterminator="\n")
                        row_writer.writeheader()
                    row_writer.writerows(tests)
                    row_file.flush()
                    evals += sum(int(test["plans"]) for test in tests)
                    row_starts += 1
                    if any(float(test["best_full_side"]) > 0 for test in tests):
                        complete.append(path)
                else:
                    reserved_insert -= reserved
                    entries, best = future.result()
                    if not entries:
                        raise RuntimeError("An insertion block did not produce any starts")
                    insertion_writer.writerows(entries)
                    insertion_file.flush()
                    attempts += len(entries)
                    insertion_batches += 1
                    leaders.append(best)
            snapshot = progress(args.output, evals, attempts, row_starts, insertion_batches, start)
            now = perf_counter()
            if now >= next_message:
                print(f"{evals:,} row evaluations and {attempts:,} insertion attempts completed", flush=True)
                next_message = now + 35
    return snapshot, leaders, complete


def finish_screen(library, finalist, reference_side, target):
    name, label, box, screened_violation, loss, initial = finalist
    pressure = Pressure(library)
    best = None
    best_side = math.inf
    lowest = math.inf
    for route in ((box + 0.018, box), (box + 0.065, reference_side - 0.0001, target)):
        pose = initial.copy()
        for length, limit in zip(route, (420, 1050, 1700)):
            pose = pressure.repair(pose, length, limit)
            _, _, violation = pressure.objective(recenter(pose, target).ravel(), N, target)
            lowest = min(lowest, violation)
            safe = add_clearance(pose)
            if safe is not None and max(spans(safe)) < best_side:
                best, best_side = safe, float(max(spans(safe)))
        normalized = normalize(pose)
        delta = linear_step(normalized, 0.008, time_limit=2, release_upright=True, method="highs-ipm")
        fitted = None if delta is None else add_clearance(normalize(normalized + delta))
        if fitted is not None and max(spans(fitted)) < best_side:
            best, best_side = fitted, float(max(spans(fitted)))
    if best is not None and best_side < reference_side + 0.007:
        for trust in (0.006, 0.002, 0.0006):
            best = try_step(normalize(best), trust, release_upright=True, method="highs-ipm")
        best_side = float(max(spans(best)))
    return (name, label, box, screened_violation, loss, lowest, best_side), best


def run(args):
    receipt, sides = DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv"
    reference, lengths, layouts = load_reference(BASELINE, receipt, sides)
    before = float(lengths[N])
    target = next(float(row["reported_frontier_side"]) for row in read_csv(DATED / "submission_9_frontier_gaps.csv")
                  if int(row["n"]) == N)
    subprocess.run([str(args.binary), "--check"], check=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "rows").mkdir()
    bank, donor_side = make_bank(args.output, np.asarray(layouts[N], dtype=float), target, args.pairs_per_step)
    print(f"Prepared {len(bank)} distinct patch starts", flush=True)
    totals, screen_results, full = run_budgets(args, bank, target, before)

    # The box side changes the meaning of the residual. Keep finalists from both box sizes.
    reported = sorted((row for row in screen_results if row[2] <= target), key=lambda row: row[3:5])
    near = sorted((row for row in screen_results if row[2] > target), key=lambda row: row[3:5])
    limit = args.finalists // 2
    chosen = reported[:args.finalists - limit] + near[:limit]
    np.savez_compressed(args.output / "finalist_starts.npz", labels=[row[0] for row in chosen],
                        box=[row[2] for row in chosen], poses=np.asarray([row[-1] for row in chosen]))
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "finalists.csv").open("x", newline="", encoding="utf-8") as file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("seed", "parent", "screen_box", "screen_violation", "screen_loss",
                         "lowest_reported_box_violation", "dilated_side"))
        for index, (row, pose) in enumerate(pool.map(finish_screen, [args.library] * len(chosen), chosen,
                                                   [before] * len(chosen), [target] * len(chosen)), 1):
            writer.writerow(row)
            file.flush()
            if pose is not None and row[-1] < before + 0.02:
                path = args.output / f"full_{row[0]}.csv"
                save_candidates(path, {N: list(decimal_rows(pose))})
                full.append(path)
            if index % 8 == 0 or index == len(chosen):
                print(f"Deep repair finished for {index}/{len(chosen)} screened insertions", flush=True)

    # Inspect any saved full-count geometry, then merge certified improvements if present.
    checks = []
    seen = set()
    with (args.output / "v20_checks.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "verified_side", "reason"))
        for path in full:
            for n, rows in groups(path):
                key = tuple(rows)
                if key in seen:
                    continue
                seen.add(key)
                _, _, exact, reason = verify((n, rows))
                writer.writerow((path.relative_to(args.output), exact, reason))
                checks.append((exact, reason))
    promising = list(promising_groups(full, lengths, layouts))
    score = reference["official_metric_score"]
    changes = {}
    if promising:
        certified = args.output / "certified"
        certify(BASELINE, receipt, sides, full, certified, 1)
        delta = json.loads((certified / "result.json").read_bytes())
        score, changes = delta["official_metric_score"], delta["changes"]
    trials = read_csv(args.output / "row_trials.csv")
    tested_box = [row for row in trials if float(row["test_side"]) <= target + 1e-10]
    finalists = read_csv(args.output / "finalists.csv")
    report = {**totals, "n": N, "reference_sha256": reference["sha256"],
              "reference_official_score": reference["official_metric_score"], "best_official_score": score,
              "incumbent_side": before, "reported_side": target, "verified_donor_side": donor_side,
              "best_count_at_reported_side_or_smaller": max((int(row["staggered_count"]) for row in tested_box), default=0),
              "full_count_layouts_checked": len(checks), "full_count_layouts_verified": sum(bool(side) for side, _ in checks),
              "best_verified_full_count_side": min((float(side) for side, _ in checks if side), default=None),
              "finalists": len(chosen), "smallest_reported_box_violation_after_deep_repair": min(
                  (float(row["lowest_reported_box_violation"]) for row in finalists), default=None),
              "verified_improvements": changes}
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--row-budget", type=int, default=100_000_000)
    parser.add_argument("--attempts", type=int, default=9000)
    parser.add_argument("--finalists", type=int, default=40)
    parser.add_argument("--pairs-per-step", type=int, default=44)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.row_budget, args.attempts, args.finalists, args.pairs_per_step, args.workers) < 1:
        parser.error("budgets and workers must be positive")
    args.binary, args.library, args.output = (path.resolve() for path in (args.binary, args.library, args.output))
    run(args)
