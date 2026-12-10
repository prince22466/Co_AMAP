"""Batch many softened packing starts on the local OpenCL GPU."""

import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time

from angle_modes import variants
from basin_search import kick, numerical_cost
from polish import (
    CLEARANCE, HEADER, ROOT, WORK, add_clearance, decimal_rows, groups, normalize,
    linear_step, np, score, spans, try_step, write_rows,
)
from pressure_search import deletion_seeds, insertion_seeds, objective, recenter, settle
from scipy.spatial import cKDTree


sys.path.insert(0, str(WORK / "clpackages"))
os.environ["PYOPENCL_NO_CACHE"] = "1"
import pyopencl as cl


STAGES = (
    (-0.032, 0.0105, 3),
    (-0.010, 0.0065, 3),
    (-0.003, 0.0035, 4),
    (0.000002, 0.0016, 6),
    (0.000002, 0.00055, 6),
)
STEPS_PER_LAUNCH = 80


def accelerator(device_type=cl.device_type.GPU, kernel_source=None):
    devices = [
        device for platform in cl.get_platforms()
        for device in platform.get_devices(device_type=cl.device_type.ALL)
        if device.type & device_type
    ]
    if not devices:
        raise RuntimeError("The OpenCL ICD reports no device of the requested type")
    device = devices[0]
    context = cl.Context([device])
    queue = cl.CommandQueue(context)
    source = kernel_source if kernel_source is not None else (WORK / "opencl_pressure.cl").read_text(encoding="utf-8")
    program = cl.Program(context, source).build(options=["-cl-std=CL1.2"],
                                               cache_dir=str(WORK / "clcache"))
    print(f"OpenCL device {device.name}, local memory {device.local_mem_size}", flush=True)
    return context, queue, cl.Kernel(program, "relax"), device


def adjacencies(poses, trust):
    pairs = []
    stride = 0
    for pose in poses:
        tree = cKDTree(pose[:, :2])
        near = tree.query_ball_tree(tree, np.sqrt(2) + 2.0 * trust + 1e-5, p=np.inf)
        for i, row in enumerate(near):
            row.remove(i)
            stride = max(stride, len(row))
        pairs.append(near)
    stride = max(stride, 1)
    result = np.full((len(poses), len(poses[0]), stride), -1, dtype=np.int32)
    for c, table in enumerate(pairs):
        for i, row in enumerate(table):
            result[c, i, :len(row)] = row
    return result


def evolve(runtime, seeds, side, scale):
    context, queue, kernel, device = runtime
    chains, n, _ = seeds.shape
    buf = np.zeros((chains, n, 4), dtype=np.float32)
    buf[:, :, :3] = seeds
    trust = 0.29
    near = adjacencies(buf[:, :, :3], trust)
    mem = cl.mem_flags
    state = cl.Buffer(context, mem.READ_WRITE | mem.COPY_HOST_PTR, hostbuf=buf)
    refs = cl.Buffer(context, mem.READ_ONLY | mem.COPY_HOST_PTR, hostbuf=buf)
    zeroes = np.zeros_like(buf)
    momentum = cl.Buffer(context, mem.READ_WRITE | mem.COPY_HOST_PTR, hostbuf=zeroes)
    variance = cl.Buffer(context, mem.READ_WRITE | mem.COPY_HOST_PTR, hostbuf=zeroes)
    links = cl.Buffer(context, mem.READ_ONLY | mem.COPY_HOST_PTR, hostbuf=near)
    workgroup = 64
    if 40*n > device.local_mem_size:
        raise RuntimeError(f"OpenCL work group needs {40*n} bytes for puzzle {n}")
    localsize = (cl.LocalMemory(16*n), cl.LocalMemory(16*n), cl.LocalMemory(8*n))
    for margin, rate, chunks in STAGES:
        for _ in range(max(1, round(chunks * scale))):
            kernel(queue, (workgroup * chains,), (workgroup,), state, refs, momentum, variance,
                   links, np.int32(n), np.int32(near.shape[-1]), np.int32(STEPS_PER_LAUNCH),
                   np.float32(side), np.float32(margin), np.float32(rate), np.float32(trust),
                   *localsize).wait()
    cl.enqueue_copy(queue, buf, state).wait()
    return buf[:, :, :3].astype(float)


def seeds_for(n, base, donors, target, rng, count, external, external_only):
    if external_only:
        pool = list(external)
        if not pool:
            raise ValueError(f"No lattice seeds were supplied for puzzle {n}")
    else:
        pool = [base, *external[: max(1, count // 2)]]
    if not external_only:
        mode_seeds = [seed for _, seed in variants(base, rng)]
        pool.extend(mode_seeds[::2])
        for m, pose in donors.items():
            if m == n - 1:
                pool.extend(insertion_seeds(pose, target, 4))
            elif m == n + 1:
                pool.extend(deletion_seeds(pose, target, 4))
    original = list(pool)
    while len(pool) < count:
        parent = original[rng.integers(len(original))]
        moved = kick(parent, rng, rng.choice((0.08, 0.16, 0.27, 0.44, 0.65)))
        pool.append(moved)
    return np.array([recenter(pose, target) for pose in pool[:count]])


def refine(poses, n, target, original, iterations, cpu_top, sweep):
    ranked = sorted(
        ((numerical_cost(layout, target), idx) for idx, layout in enumerate(poses)),
        key=lambda item: item[0],
    )
    best_side = original
    best = None
    limit = 1 if sweep else max(cpu_top, 3)
    for _, idx in ranked[:limit]:
        seed = normalize(poses[idx])
        if sweep:
            immediate = add_clearance(seed)
            if immediate is not None and max(spans(immediate)) < best_side - 1e-7:
                best_side, best = max(spans(immediate)), immediate
        for trust in ((0,) if sweep else (0, 0.003)):
            step = linear_step(seed, trust, time_limit=0.25 if sweep else 3.0)
            if step is None:
                continue
            safe = add_clearance(normalize(seed + step))
            if safe is not None and max(spans(safe)) < best_side - 1e-7:
                best_side, best = max(spans(safe)), safe
    if best is None:
        for _, idx in ranked[:cpu_top]:
            trial, violation = settle(poses[idx], target, iterations, CLEARANCE)
            if violation > 0.004:
                continue
            safe = add_clearance(trial)
            if safe is None:
                continue
            safe = try_step(normalize(safe), 0.004)
            value = max(spans(safe))
            if value < best_side - 1e-7:
                best_side, best = value, safe
    return best_side, best, ranked[0][0]


def pool_cycles(runtime, seeds, base, n, target, rng, args):
    elite = []
    for cycle in range(args.epochs):
        loose = (0.075 * (1 - cycle / (args.epochs - 1))**2
                 if args.external_only and args.epochs > 1 else 0)
        length = target + loose
        if loose > 0:
            seeds = np.asarray([recenter(pose, length) for pose in seeds])
        complete = evolve(runtime, seeds, length, args.scale)
        if args.epochs == 1:
            return complete
        degrees = []
        for layout in [*complete, *(t[2] for t in elite)]:
            pose = recenter(layout, length)
            energy, _, residual = objective(pose.ravel(), n, length)
            degrees.append((energy, residual, pose))
        elite = []
        existing = set()
        for energy, residual, pose in degrees:
            key = (round(energy, 10), round(residual, 7))
            if key not in existing:
                elite.append((energy, residual, pose))
                existing.add(key)
        elite.sort(key=lambda t: (t[0], t[1]))
        del elite[12:]
        if cycle + 1 == args.epochs:
            break
        seeds = [layout for _, _, layout in elite[:3]]
        for i in range(len(seeds), args.chains):
            use_base = i % 7 == 0 and not args.external_only
            original = base if use_base else elite[min(len(elite)-1, rng.geometric(0.35)-1)][2]
            perturbation = rng.choice((0.07, 0.13, 0.23, 0.43, 0.70))
            seeds.append(recenter(kick(original, rng, perturbation), target))
        seeds = np.asarray(seeds)
    return np.asarray([pose for _, _, pose in elite])


def main(args):
    runtime = accelerator()
    base = {n: normalize(np.asarray(r, dtype=float))
            for n, r in groups(ROOT / "submissions" / "submission_7.csv")}
    sides = {n: max(spans(placement)) for n, placement in base.items()}
    extra = {}
    for path in args.seed_table:
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                by_n = extra.setdefault(int(row["n"]), {})
                seed = by_n.setdefault((path, int(row["seed"])), [])
                if int(row["square_id"]) != len(seed):
                    raise ValueError(f"{path}: out-of-order seed coordinates")
                seed.append([float(row[c]) for c in ("x", "y", "angle")])
    if args.n:
        offers = [(n, sides[n] - 0.02) for n in args.n]
    else:
        with (WORK / "quick_targets.csv").open(newline="", encoding="utf-8") as file:
            offers = [(int(r["n"]), float(r["record_side"])) for r in csv.DictReader(file)
                      if args.min_n <= int(r["n"]) <= args.max_n and int(r["n"]) in base]
    changes = {}
    with (WORK / f"{args.label}_trials.csv").open("w", newline="") as log:
        report = csv.writer(log, lineterminator="\n")
        report.writerow(["n", "old_side", "new_side", "record_side", "gpu_seconds",
                         "cpu_seconds", "best_gpu_penalty"])
        for n, record in offers[args.skip:args.skip + args.limit]:
            before = sides[n]
            close = max(math.sqrt(n), before - min(args.max_shrink, (before - record)*0.45))
            donors = {m: base[m] for m in (n-1, n+1) if m in base}
            rng = np.random.default_rng(args.seed + n)
            extra_poses = [np.asarray(pose) for pose in extra.get(n, {}).values()
                           if len(pose) == n]
            poses = seeds_for(n, base[n], donors, close, rng, args.chains, extra_poses,
                              args.external_only)
            t = time.perf_counter()
            finished = pool_cycles(runtime, poses, base[n], n, close, rng, args)
            gpu = time.perf_counter() - t
            start = time.perf_counter()
            new, winner, penalty = refine(finished, n, close, before, args.cpu_iterations,
                                          args.cpu_top, args.sweep)
            cpu = time.perf_counter() - start
            print(f"{n}: {before:.9f} -> {new:.9f}  "
                  f"GPU {gpu:.2f}s CPU {cpu:.2f}s penalty {penalty:.3e}", flush=True)
            report.writerow([n, before, new, record, gpu, cpu, penalty])
            log.flush()
            if winner is not None:
                changes[n] = winner
                sides[n] = new
                with (WORK / f"{args.label}_candidate.csv").open("w", newline="") as file:
                    out = csv.writer(file, lineterminator="\n")
                    out.writerow(HEADER)
                    for m, placement in sorted(changes.items()):
                        write_rows(out, m, decimal_rows(placement))
                print(f"Updated score {score(sides):.10f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="*")
    parser.add_argument("--min-n", default=150, type=int)
    parser.add_argument("--max-n", default=1000, type=int)
    parser.add_argument("--limit", default=20, type=int)
    parser.add_argument("--skip", default=0, type=int)
    parser.add_argument("--chains", default=24, type=int)
    parser.add_argument("--scale", default=1.0, type=float)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--seed", type=int, default=190971)
    parser.add_argument("--cpu-iterations", default=700, type=int)
    parser.add_argument("--cpu-top", default=2, type=int)
    parser.add_argument("--max-shrink", default=0.005, type=float)
    parser.add_argument("--seed-table", type=Path, nargs="*", default=[])
    parser.add_argument("--external-only", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--label", default="opencl")
    main(parser.parse_args())
