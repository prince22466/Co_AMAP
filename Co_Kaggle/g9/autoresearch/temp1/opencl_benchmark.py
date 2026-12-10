"""Time the same packing-relaxation batches on the Intel CPU and GPU."""

import argparse
import json
from statistics import median
import time

from basin_search import numerical_cost
from opencl_search import (
    STAGES, STEPS_PER_LAUNCH, accelerator, cl, evolve, seeds_for,
)
from polish import ROOT, WORK, groups, normalize, np, spans


def main(args):
    source = ROOT / "submissions" / "submission_7.csv"
    requested = set(args.n)
    base = {n: normalize(np.asarray(r, dtype=float)) for n, r in groups(source)
            if n in requested}
    if base.keys() != requested:
        raise ValueError(f"No baseline packing for {sorted(requested - base.keys())}")
    runtimes = {"gpu": accelerator(cl.device_type.GPU),
                "cpu": accelerator(cl.device_type.CPU)}
    details = []
    steps = STEPS_PER_LAUNCH * sum(max(1, round(chunks * args.scale))
                                   for _, _, chunks in STAGES)
    for n in args.n:
        initial = base[n]
        side = max(spans(initial)) - 0.005
        rng = np.random.default_rng(4137+n)
        seeds = seeds_for(n, initial, {}, side, rng, args.chains, [], False)
        timings = {"gpu": [], "cpu": []}
        residuals = {"gpu": [], "cpu": []}
        for runtime in runtimes.values():
            evolve(runtime, seeds, side, args.scale)
        for i in range(args.repeats):
            order = ("cpu", "gpu") if i % 2 else ("gpu", "cpu")
            for kind in order:
                start = time.perf_counter()
                result = evolve(runtimes[kind], seeds, side, args.scale)
                timings[kind].append(time.perf_counter() - start)
                residuals[kind].append(min(numerical_cost(pose, side) for pose in result))
        gpu = median(timings["gpu"])
        cpu = median(timings["cpu"])
        values = {
            "n": n,
            "chains": args.chains,
            "steps_per_chain": steps,
            "gpu_median_seconds": gpu,
            "cpu_median_seconds": cpu,
            "cpu_time_divided_by_gpu_time": cpu / gpu,
            "gpu_trials_seconds": timings["gpu"],
            "cpu_trials_seconds": timings["cpu"],
            "gpu_best_overlap_penalty": min(residuals["gpu"]),
            "cpu_best_overlap_penalty": min(residuals["cpu"]),
        }
        details.append(values)
        print(f"n={n}, {args.chains} chains, {steps} steps each: "
              f"GPU {gpu:.3f}s, CPU {cpu:.3f}s, ratio {cpu/gpu:.2f}x", flush=True)
    report = {
        "devices": {k: v[3].name for k, v in runtimes.items()},
        "repeats_per_device": args.repeats,
        "measurement": "Median elapsed time including buffers, neighbor lists, kernel launches "
                       "and output transfers, after one warm-up per device and size.",
        "batches": details,
    }
    (WORK / "opencl_benchmark.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[367, 738])
    parser.add_argument("--chains", type=int, default=24)
    parser.add_argument("--scale", type=float, default=0.55)
    parser.add_argument("--repeats", type=int, default=3)
    main(parser.parse_args())
