"""Screen band perturbations with CUDA, refine on CPU and verify packing deltas."""

import csv
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side, save_candidates
from autoresearch.common.polish import (
    CLEARANCE, add_clearance, decimal_rows, half_extent, normalize, spans, try_step,
)
from autoresearch.common.score_official import score_from_lengths, verify
from autoresearch.temp2.rigid_seeds import rigid_layouts


SOURCE = Path(__file__).resolve().parent
TRUST = 0.29
STAGES = ((-0.032, 0.0105, 3), (-0.010, 0.0065, 3), (-0.003, 0.0035, 4),
          (0.000002, 0.0016, 6), (0.000002, 0.00055, 6))


def recenter(pose, length):
    pose = normalize(pose)
    pose[:, :2] += (length - spans(pose)) / 2
    return pose


def nearby(packed):
    lists = []
    stride = 1
    for pose in packed:
        tree = cKDTree(pose[:, :2])
        links = tree.query_ball_tree(tree, np.sqrt(2) + 2*TRUST + 1e-5, p=np.inf)
        for i, link in enumerate(links):
            link.remove(i)
            stride = max(stride, len(link))
        lists.append(links)
    result = np.full((len(packed), packed.shape[1], stride), -1, dtype=np.int32)
    for chain, links in enumerate(lists):
        for i, link in enumerate(links):
            result[chain, i, :len(link)] = link
    return result


def screen(cupy, device, seeds, target, scale):
    packed = np.zeros((*seeds.shape[:2], 4), dtype=np.float32)
    packed[:, :, :3] = seeds
    links = nearby(packed)
    chains, n = packed.shape[:2]
    with cupy.cuda.Device(device):
        kernel = cupy.RawKernel((SOURCE / "relax.cu").read_text(encoding="utf-8"), "relax")
        state = cupy.asarray(packed)
        references = state.copy()
        moment, variance = cupy.zeros_like(state), cupy.zeros_like(state)
        neighbors = cupy.asarray(links)
        boxes = cupy.asarray(np.broadcast_to(np.float32(target), (chains,)).copy())
        dimensions = (np.int32(n), np.int32(links.shape[-1]), np.int32(80))
        for margin, rate, chunks in STAGES:
            parameters = tuple(map(np.float32, (margin, rate, TRUST)))
            for _ in range(max(1, round(chunks * scale))):
                kernel((chains,), (64,), (state, references, moment, variance, neighbors, boxes,
                                          *dimensions, *parameters), shared_mem=40*n)
        proposals = cupy.asnumpy(state[:, :, :3]).astype(float)
    if not np.isfinite(proposals).all():
        raise RuntimeError(f"CUDA returned a nonfinite pose for n={n}")
    return proposals


def reference_pose(n, layouts):
    if n in layouts:
        return normalize(np.asarray(layouts[n], dtype=float))
    slots = np.arange(n)
    width = grid_side(n)
    return np.column_stack((slots % width + 0.5, slots // width + 0.5, np.zeros(n)))


def donor_layouts(n, lengths, layouts):
    """Use nearby sizes to start from different arrangements of the bands."""
    before = float(lengths[n]) if lengths[n] else grid_side(n)
    k = math.isqrt(n - 1)
    inner = n - (2*k - 1)
    donors = []
    if inner in layouts and lengths[inner] and float(lengths[inner]) + 1 <= before + 0.09:
        pose = reference_pose(inner, layouts)
        end = max(spans(pose)) + 1e-8
        row = np.column_stack((np.arange(k) + 0.5, np.full(k, end + 0.5), np.zeros(k)))
        col = np.column_stack((np.full(k - 1, end + 0.5), np.arange(k - 1) + 0.5, np.zeros(k - 1)))
        donors.append((f"border_from_{inner}", np.vstack((pose, row, col))))

    for m in (n + 1, n + 2):
        if m not in layouts or not lengths[m] or float(lengths[m]) > before + 0.09:
            continue
        pose = reference_pose(m, layouts)
        extent = half_extent(pose[:, 2, None])
        for axis in (0, 1):
            for sign in (-1, 1):
                edge = sign * pose[:, axis] + extent[:, 0]
                remove = np.argsort(edge)[-(m-n):]
                donors.append((f"crop_from_{m}", np.delete(pose, remove, axis=0)))
    return donors


def starting_layouts(base, count, rng, donors=(), strategy="band"):
    """Shift, shear or turn coherent groups around a tilted tile."""
    origins = [("control", base), *donors][:count]
    if strategy == "rigid":
        return rigid_layouts(origins, count, rng)
    families, poses = map(list, zip(*origins, strict=True))
    for i in range(count - len(origins)):
        origin, parent = origins[i % len(origins)]
        mode = (i // len(origins)) % 3
        angles = parent[:, 2]
        tilted = np.flatnonzero(np.abs(angles) > 0.09)
        if len(tilted) == 0:
            tilted = np.arange(len(parent))
        anchor = rng.choice(tilted)
        angle = angles[anchor] + rng.choice((0, np.pi/2))
        axis = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-axis[1], axis[0]])
        relative = parent[:, :2] - parent[anchor, :2]
        u, v = relative @ axis, relative @ normal
        footprint = np.exp(-0.5 * ((u / rng.uniform(2.5, 8.0))**2 + (v / rng.uniform(1.0, 3.2))**2))
        displacement = rng.choice((-1, 1)) * rng.uniform(0.07, 0.50)
        proposal = parent.copy()
        if mode == 0:
            weight = footprint * (1 + np.tanh(v / 0.45)) / 2
            proposal[:, :2] += displacement * weight[:, None] * axis
            family = "band_shift"
        elif mode == 1:
            weight = footprint * np.tanh(v / 0.5)
            proposal[:, :2] += displacement * weight[:, None] * axis
            proposal[:, 2] += 0.4 * displacement * footprint * np.tanh(u)
            family = "band_shear"
        else:
            tilted_region = np.cos(2 * (angles - angles[anchor]))**6
            weight = footprint * tilted_region
            proposal[:, 2] += 0.6 * displacement * weight
            proposal[:, :2] += 0.6 * displacement * weight[:, None] * normal
            family = "band_turn"
        families.append(family if origin == "control" else f"{origin}/{family}")
        poses.append(proposal)
    return families, poses


class Pressure:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        self.function = self.library.packing_energy
        self.pointer = ctypes.POINTER(ctypes.c_double)
        self.function.argtypes = [self.pointer, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                  self.pointer, self.pointer]
        self.function.restype = ctypes.c_double

    def objective(self, coordinates, n, length):
        gradient = np.empty_like(coordinates)
        worst = ctypes.c_double()
        value = self.function(coordinates.ctypes.data_as(self.pointer), n, length, CLEARANCE,
                              gradient.ctypes.data_as(self.pointer), ctypes.byref(worst))
        return value, gradient, worst.value

    def repair(self, pose, length, iterations):
        n = len(pose)
        objective = lambda value: self.objective(value, n, length)[:2]
        result = minimize(objective, recenter(pose, length).ravel(), method="L-BFGS-B", jac=True,
                          options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": iterations, "maxls": 30})
        return normalize(result.x.reshape(n, 3))


def finalists(proposals, families, pressure, target, cpu_top):
    targets = np.broadcast_to(target, (len(proposals),))
    ranked = sorted((pressure.objective(recenter(pose, length).ravel(), len(pose), length)[0], i)
                    for i, (pose, length) in enumerate(zip(proposals, targets, strict=True)))
    categories = targets if np.ptp(targets) > 0 else families
    distinct = list(dict.fromkeys(categories[i] for _, i in ranked))
    leading = [next(i for _, i in ranked if categories[i] == category) for category in distinct]
    if len(leading) < cpu_top:
        leading.extend(i for _, i in ranked if i not in leading)
    return ranked[0][0], leading[:cpu_top]


def screen_round(cupy, device, seeds, target, scale):
    started = time.perf_counter()
    tight = np.broadcast_to(target, (len(seeds),))
    loose = tight + 0.04
    seed_batch = np.asarray([recenter(p, side) for p, side in zip(seeds, loose, strict=True)])
    warm = screen(cupy, device, seed_batch, loose, scale)
    warm_batch = np.asarray([recenter(p, side) for p, side in zip(warm, tight, strict=True)])
    proposals = screen(cupy, device, warm_batch, tight, scale)
    return proposals, time.perf_counter() - started


def improve(n, proposals, families, pressure, target, before, cpu_top):
    penalty, leaders = finalists(proposals, families, pressure, target, cpu_top)
    targets = np.broadcast_to(target, (len(proposals),))
    best = None
    best_side = before
    for i in leaders:
        candidate = pressure.repair(proposals[i], targets[i], 650)
        safe = add_clearance(candidate)
        if safe is None:
            continue
        safe = try_step(normalize(safe), 0.004)
        if max(spans(safe)) >= best_side - 1e-8:
            continue
        rows = list(decimal_rows(safe))
        _, _, exact, reason = verify((n, rows))
        if exact is None:
            print(f"n={n} candidate rejected by v20 ({reason})", flush=True)
        elif float(exact) < best_side - 1e-8:
            best_side = float(exact)
            best = safe, exact, rows, families[i]
    return penalty, best_side, best


def run(data, output, sizes, chains=128, cpu_top=4, scale=1.0, rounds=1, seed=218617, strategy="band"):
    import cupy

    output.mkdir(parents=True, exist_ok=False)
    devices = [cupy.cuda.runtime.getDeviceProperties(i)["name"]
               for i in range(cupy.cuda.runtime.getDeviceCount())]
    names = [name.decode() if isinstance(name, bytes) else str(name) for name in devices]
    if not names:
        raise RuntimeError("The Kaggle session needs a CUDA GPU accelerator")
    baseline, lengths, layouts = load_reference(data / "submission_8.csv", data / "submission_8.json",
                                                data / "submission_8_verified_sides.csv")
    targets = {}
    with (data / "frontier_targets.csv").open(newline="", encoding="utf-8") as file:
        targets = {int(row["n"]): float(row["record_side"]) for row in csv.DictReader(file)}

    library = output / "pressure.so"
    subprocess.run(["g++", "-std=c++20", "-O3", "-shared", "-fPIC",
                    str(SOURCE.parent / "common" / "cpp" / "pressure.cpp"), "-o", str(library)], check=True)
    pressure = Pressure(library)
    print(f"CUDA devices {names}. Verified baseline {baseline['official_metric_score']:.12f}", flush=True)
    selected = {}
    bases = {n: reference_pose(n, layouts) for n in sizes}
    donors = {n: donor_layouts(n, lengths, layouts) for n in sizes}
    rngs = {n: np.random.default_rng(seed + n) for n in sizes}
    with ((output / "trials.csv").open("w", encoding="utf-8", newline="") as log,
          ThreadPoolExecutor(max_workers=len(names)) as workers):
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("n", "round", "device", "chains", "old_side", "target_side", "best_side",
                         "screen_seconds", "refine_seconds", "best_penalty", "certified_gain", "family"))
        for round_index in range(rounds):
            for offset in range(0, len(sizes), len(names)):
                jobs = []
                for device, n in enumerate(sizes[offset:offset+len(names)]):
                    before = float(lengths[n]) if lengths[n] else grid_side(n)
                    shrink = np.clip(0.3*(before-targets[n]), 0.0, 0.003)
                    target = max(math.sqrt(n), before - shrink)
                    families, seeds = starting_layouts(bases[n], chains, rngs[n], donors[n], strategy)
                    if strategy == "sweep":
                        sample = np.resize(shrink * np.array([1.0, 0.25, 0.04, 0.005]), chains)
                        rngs[n].shuffle(sample)
                        target = np.maximum(math.sqrt(n), before-sample)
                    future = workers.submit(screen_round, cupy, device, seeds, target, scale)
                    jobs.append((n, device, before, target, families, future))

                for n, device, before, target, families, future in jobs:
                    proposals, gpu_time = future.result()
                    started = time.perf_counter()
                    penalty, best, winner = improve(n, proposals, families, pressure, target, before, cpu_top)
                    family = ""
                    if winner is not None:
                        bases[n], lengths[n], selected[n], family = winner
                        save_candidates(output / "candidate.csv", selected)
                    cpu_time = time.perf_counter() - started
                    gain = (before-best)/math.sqrt(n)
                    writer.writerow((n, round_index, names[device], chains, before, float(np.min(target)), best, gpu_time,
                                     cpu_time, penalty, gain, family))
                    log.flush()
                    print(f"n={n} round={round_index} CUDA {gpu_time:.2f}s CPU {cpu_time:.2f}s "
                          f"side {before:.10f} -> {best:.10f} score gain {gain:.3g}", flush=True)

    save_candidates(output / "candidate.csv", selected)
    report = {"baseline_sha256": baseline["sha256"], "baseline_score": baseline["official_metric_score"],
              "merged_score": score_from_lengths(lengths), "improved_sizes": sorted(selected),
              "devices": names, "sizes": list(sizes), "chains": chains, "rounds": rounds,
              "seed": seed, "strategy": strategy}
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
