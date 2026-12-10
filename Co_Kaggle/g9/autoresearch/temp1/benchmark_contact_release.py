"""Measure CPU and GPU screening with the same contact-release seeds."""

import json
from statistics import median
import time

from contact_release import load_contacts, releases
from neighbor_morph import centered, compression
from opencl_search import accelerator, cl, refine
from polish import WORK, groups, normalize, np, spans
from profile_baselines import SUBMISSION_8


def benchmark(n, pose, devices):
    before = max(spans(pose))
    target = before - 0.004
    prepared = time.perf_counter()
    anchors = load_contacts(pose)
    rng = np.random.default_rng(325771 + n)
    seeds = [(m, centered(seed)) for m, seed in releases(pose, anchors, rng)]
    prep = time.perf_counter() - prepared
    screening = {kind: [] for kind in devices}
    proposals = {}
    for runtime in devices.values():
        compression(runtime, seeds, target, n, 0.8)
    for order in (("cpu", "gpu"), ("gpu", "cpu"), ("cpu", "gpu")):
        for kind in order:
            elapsed = time.perf_counter()
            proposals[kind] = compression(devices[kind], seeds, target, n, 0.8)
            screening[kind].append(time.perf_counter() - elapsed)
    report = {}
    for kind in devices:
        elapsed = time.perf_counter()
        result, _, penalty = refine(proposals[kind], n, target, before, 650, 2, False)
        refinement = time.perf_counter() - elapsed
        report[kind] = {
            "screening_trials_seconds": screening[kind],
            "screening_median_seconds": median(screening[kind]),
            "cpu_refinement_seconds": refinement,
            "best_penalty": penalty,
            "old_side": before,
            "new_side": result,
        }
    print(f"n={n}, seeds={len(seeds)}, CPU screen {median(screening['cpu']):.3f}s, "
          f"GPU screen {median(screening['gpu']):.3f}s", flush=True)
    return {"n": n, "seeds": len(seeds), "cpu_seed_setup_seconds": prep, **report}


def main():
    sizes = {367, 738}
    source = SUBMISSION_8
    packings = {n: normalize(np.asarray(rows, dtype=float)) for n, rows in groups(source) if n in sizes}
    devices = {"cpu": accelerator(cl.device_type.CPU), "gpu": accelerator(cl.device_type.GPU)}
    report = {"source": source.name, "devices": {kind: runtime[3].name for kind, runtime in devices.items()},
              "batches": [benchmark(n, packings[n], devices) for n in sorted(sizes)]}
    (WORK / "contact_release_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
