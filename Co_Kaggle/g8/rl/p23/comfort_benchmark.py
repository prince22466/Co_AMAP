"""Replay both P23 versions on the exact development and transfer panels in paired.json."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

from ..common.evaluation import save_json
from ..common.simulator import default_data_root
from ..p10.checkpoint import load_policy as load_p10
from . import benchmark
from .checkpoint import load_policy

BASELINE = "dc3ea75986fe8507fff449c560b26afb7d1b5445"
BASELINE_SHA256 = "c1dbf371c7e72cd2de5e0617a0289952423bc6105696ba7b3ca9c8971a83f0c8"
PANELS = ("development", "transfer")
MODELS = ("before", "after")


def protocol(simulator_seed=None):
    # Only use the saved scenario metadata. Both policies get fresh trajectories.
    saved = json.loads(Path(__file__).with_name("paired.json").read_text(encoding="utf-8"))
    fields = ("scenario", "source", "seed", "steps", "simulator_seeds")
    panels = {name: [{key: pair["p23"][key] for key in fields} for pair in saved[name]["pairs"]]
            for name in PANELS}
    if simulator_seed is not None:
        if not 0 <= simulator_seed < 2**32:
            raise ValueError("Simulator seed must be a uint32")
        for cases in panels.values():
            for case in cases:
                case["simulator_seeds"] = {
                    "occupancy": simulator_seed, "convection": (simulator_seed + 1) % (2**32)
                }
    return panels


def summarize(pairs):
    result = benchmark.summarize(pairs, MODELS)
    delta = result["component_delta"]
    for model in MODELS:
        result[f"{model}_components"] = {
            k: fmean(pair[model]["loss_components"][k] for pair in pairs) for k in delta
        }
    result["passed"] = delta["comfort"] < 0 and delta["energy"] <= 0 and delta["carbon"] <= 0
    return result


def report(panels, simulator_seed=None):
    from ..p10.evaluate import check

    result = {"baseline_commit": BASELINE}
    for name, cases in protocol(simulator_seed).items():
        pairs = panels[name]
        for case, pair in zip(cases, pairs, strict=True):
            for model in MODELS:
                check(pair[model], model, case, case["steps"])
        result[name] = {"summary": summarize(pairs), "pairs": pairs}
    result["overall"] = summarize([p for name in PANELS for p in panels[name]])
    result["passed"] = all(result[name]["summary"]["passed"] for name in PANELS)
    return result


def run_pair(job, *, source):
    # The pinned file uses package-relative imports. Give it a separate module namespace.
    namespace = {"__package__": __package__, "__name__": f"{__package__}.before"}
    exec(compile(source, f"{BASELINE}:model.py", "exec"), namespace)

    def before():
        return namespace["AdaptiveBuildingActor"](load_p10().parent)

    return benchmark.run_pair(job, (("before", before), ("after", load_policy)))


def evaluate(baseline, out, workers, simulator_seed=None):
    source = baseline.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != BASELINE_SHA256:
        raise ValueError(f"Expected Co_Kaggle/g8/rl/p23/model.py from {BASELINE}")
    root = default_data_root()
    if out.is_relative_to(root) or workers < 1:
        raise ValueError("Choose an output outside Data and a positive worker count")
    out.mkdir(parents=True, exist_ok=True)
    entries = [(name, c) for name, cases in protocol(simulator_seed).items() for c in cases]
    configs = benchmark.scenario_configs(root, out, [c for _, c in entries])
    jobs = [(root, {k: c[k] for k in ("scenario", "source", "seed")},
             configs[c["scenario"]], c["steps"], c["simulator_seeds"]["occupancy"])
            for _, c in entries]
    panels = {name: [] for name in PANELS}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = pool.map(partial(run_pair, source=source), jobs)
        for (name, case), pair in zip(entries, rows, strict=True):
            panels[name].append(pair)
            print(case["scenario"], summarize([pair])["component_delta"], flush=True)
            save_json(out / "progress.json", panels)
    result = report(panels, simulator_seed)
    save_json(out / "report.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help=f"P23 model.py from {BASELINE}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulator-seed", type=int, help="Override the occupancy seed. Convection uses seed + 1.")
    args = parser.parse_args()
    scores = evaluate(args.baseline, args.out.resolve(), args.workers, args.simulator_seed)
    for name in PANELS:
        print(name, scores[name]["summary"])
    print("overall", scores["overall"])
    if not scores["passed"]:
        raise SystemExit("Each panel must reduce comfort loss without increasing energy or carbon")
