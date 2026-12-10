"""Check whether swapping GPU local buffers speeds up the existing relaxation."""

import json
from statistics import median
import time

from opencl_search import accelerator, evolve, seeds_for
from polish import WORK, groups, normalize, np, spans
from profile_baselines import SUBMISSION_8


COPY = """        for (int i = thread; i < n; i += block) {
            current[i] = next[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);"""
SWAP = """        __local float4 *previous = current;
        current = next;
        next = previous;"""


def candidates():
    source = (WORK / "opencl_pressure.cl").read_text(encoding="utf-8")
    if source.count(COPY) + source.count(SWAP) != 1:
        raise ValueError("Expected one known local-buffer update in the kernel")
    return {"copy": source.replace(SWAP, COPY), "swap": source.replace(COPY, SWAP)}


def main():
    sizes = {367, 738, 962}
    poses = {n: normalize(np.asarray(rows, dtype=float))
             for n, rows in groups(SUBMISSION_8) if n in sizes}
    devices = {kind: accelerator(kernel_source=source) for kind, source in candidates().items()}
    results = []
    for n, pose in poses.items():
        side = max(spans(pose)) - 0.004
        rng = np.random.default_rng(4137+n)
        seed = seeds_for(n, pose, {}, side, rng, 32, [], False)
        returned = {kind: evolve(device, seed, side, 0.55) for kind, device in devices.items()}
        difference = float(np.max(np.abs(returned["copy"] - returned["swap"])))
        if difference != 0:
            raise ValueError(f"Buffer swap changed the output at {n}, maximum difference {difference}")
        trials = {kind: [] for kind in devices}
        for i in range(5):
            order = ("copy", "swap") if i % 2 == 0 else ("swap", "copy")
            for kind in order:
                started = time.perf_counter()
                evolve(devices[kind], seed, side, 0.55)
                trials[kind].append(time.perf_counter() - started)
        times = {kind: median(elapsed) for kind, elapsed in trials.items()}
        ratio = times["copy"] / times["swap"]
        print(f"n={n} 32 chains: copy {times['copy']:.3f}s swap {times['swap']:.3f}s "
              f"speedup {ratio:.2f}x, maximum output difference {difference:g}", flush=True)
        results.append({"n": n, "chains": 32, "trials_seconds": trials, "median_seconds": times,
                        "speedup": ratio, "maximum_difference": difference})
    report = {"device": devices["copy"][3].name, "batches": results}
    (WORK / "opencl_buffer_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
