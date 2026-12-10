"""Explore angle-family changes at the largest measured packing gaps."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math

from polish import (
    CLEARANCE, HEADER, ROOT, WORK, add_clearance, decimal_rows, groups, normalize,
    np, score, spans, try_step, write_rows,
)
from pressure_search import objective, recenter, settle


def variants(placement, rng):
    a = placement[:, 2]
    for angle in (0.002, 0.009, 0.024):
        x = placement.copy()
        use = np.abs(a) < angle
        x[use, 2] = 0
        yield f"axis_snap_{angle}", x
    for magnitude in (0.004, 0.012, 0.025):
        x = placement.copy()
        away = np.abs(a) > 0.035
        x[away, 2] *= 1 + magnitude
        yield f"deepen_{magnitude}", x
        y = placement.copy()
        y[away, 2] *= 1 - magnitude
        yield f"flatten_{magnitude}", y
    for bin_width in (0.008, 0.018, 0.033):
        for offset in (0, rng.uniform(-0.45, 0.45)):
            x = placement.copy()
            label = np.rint(a / bin_width + offset)
            for label_id in np.unique(label):
                group = label == label_id
                if group.sum() >= 4:
                    mode = np.median(a[group])
                    x[group, 2] += (mode - a[group]) * 0.75
            yield f"cluster_{bin_width}", x
    for shear in (0.006, -0.006, 0.018, -0.018):
        x = placement.copy()
        centered = x[:, :2] - x[:, :2].mean(axis=0)
        x[:, 2] = a + np.sign(np.sin(2*a)) * shear / 2
        x[:, :2] += centered @ np.array([[0, shear], [shear, 0]]) * 0.10
        yield f"angle_shear_{shear}", x


def find(job):
    n, baseline, record, inputs, args = job
    rng = np.random.default_rng(args.seed + n)
    aim = max(math.sqrt(n), baseline - min(0.005, (baseline-record)*0.45))
    ranked = []
    for source, original in inputs:
        for action, seed in variants(original, rng):
            centered = recenter(seed, aim)
            value, _, _ = objective(centered.ravel(), n, aim)
            if value > 1e-14:
                ranked.append((value, f"{source}/{action}", seed))
    ranked.sort(key=lambda t: t[0])
    best_side = baseline
    best = None
    source = None
    low = math.inf
    for _, action, trial in ranked[:args.variants]:
        for slack in (-0.009, -0.002, CLEARANCE):
            trial, residual = settle(trial, aim, args.iterations, slack)
        low = min(low, residual)
        if residual > 0.004:
            continue
        refined = add_clearance(trial)
        if refined is None:
            continue
        refined = try_step(normalize(refined), 0.005)
        side = max(spans(refined))
        if side < best_side - 1e-7:
            best_side, best, source = side, refined, action
    return n, baseline, best_side, best, source, low


def main(args):
    paths = (ROOT / "submissions" / "submission_7.csv", ROOT / "submissions" / "submission_6.csv")
    banks = [{n: normalize(np.asarray(r, dtype=float)) for n, r in groups(path)}
             for path in paths]
    sides = {n: max(spans(pose)) for n, pose in banks[0].items()}
    shortlist = []
    with (WORK / "quick_targets.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            n = int(row["n"])
            if not args.min_n <= n <= args.max_n or n not in sides:
                continue
            baseline = sides[n]
            record = float(row["record_side"])
            inputs = {}
            for source, bank in enumerate(banks):
                if n in bank:
                    current = bank[n]
                    length = max(spans(current))
                    if length <= baseline + 0.015:
                        inputs.setdefault(round(length, 6), (source, current))
            shortlist.append((n, baseline, record, list(inputs.values()), args))
            if len(shortlist) == args.limit:
                break
    changes = {}
    with ((WORK / "angle_modes_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["n", "old_side", "new_side", "route", "minimum_residual"])
        pending = [pool.submit(find, job) for job in shortlist]
        for done, future in enumerate(as_completed(pending), 1):
            n, start, end, result, route, residual = future.result()
            writer.writerow([n, start, end, route, residual])
            log.flush()
            if result is not None:
                sides[n] = end
                changes[n] = result
                with (WORK / "angle_modes_candidate.csv").open("w", newline="") as file:
                    out = csv.writer(file, lineterminator="\n")
                    out.writerow(HEADER)
                    for m, pose in sorted(changes.items()):
                        write_rows(out, m, decimal_rows(pose))
                print(f"{n}: {start:.9f} -> {end:.9f}, geometry score {score(sides):.10f}", flush=True)
            if done % 4 == 0 or done == len(pending):
                print(f"{done}/{len(pending)} checked, {len(changes)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-n", default=150, type=int)
    parser.add_argument("--max-n", default=1000, type=int)
    parser.add_argument("--limit", default=24, type=int)
    parser.add_argument("--variants", default=12, type=int)
    parser.add_argument("--iterations", default=370, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--seed", default=105799, type=int)
    main(parser.parse_args())
