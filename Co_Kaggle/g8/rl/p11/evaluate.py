"""Score P11 to termination against the archived 42 P10 episodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

from ..common.evaluation import comparison, save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p5.train import output_writer
from ..p9.experiment import scenarios
from ..p10 import evaluate as p10
from .checkpoint import load_policy

HERE = Path(__file__).resolve().parent
REFERENCE = p10.HERE / "results/full.json"


def fingerprint(root, entries):
    inputs = p10.fingerprint(root, entries)
    for path in (REFERENCE, HERE / "model.py", HERE / "checkpoint.py", HERE / "evaluate.py"):
        key = path.relative_to(HERE.parent).as_posix()
        inputs["sha256_lf"][key] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return inputs


def episode(root, entry):
    name, source, seed, config = entry
    start = time.monotonic()
    row = rollout_residual((root, name, None, seed, load_policy()), config_path=config)
    return dict(row, model="p11", source=source, seed=seed, wall_seconds=time.monotonic() - start)


def report(candidate):
    baseline = json.loads(REFERENCE.read_text(encoding="utf-8"))["rl"]
    cases = p10.manifest()
    for model, rows in (("p10", baseline), ("p11", candidate)):
        for row, case in zip(rows, cases, strict=True):
            p10.check(row, model, case, p10.FULL_STEPS)
    paired = comparison(baseline, candidate)
    before, after = (math.fsum(r["mean_loss"] for r in rows) / len(cases)
                     for rows in (baseline, candidate))
    if before <= 0:
        raise ValueError("Invalid P10 mean")
    target = 0.8 * before
    return dict(paired, baseline_loss=before, rl_loss=after, delta=after - before,
                target_loss=target, reduction=1 - after / before, meets_20_percent=after <= target,
                wins=sum(b["mean_loss"] < a["mean_loss"] for a, b in zip(baseline, candidate)))


def evaluate(out, workers, resume):
    root = default_data_root()
    if out.is_relative_to(root):
        raise ValueError("Use an output directory outside the simulator inputs")
    out.mkdir(parents=True, exist_ok=resume)
    with output_writer(out / "report.json"):
        entries = scenarios(root, "full", out / "transfer")
        cases = p10.manifest()
        inputs = fingerprint(root, entries)
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        if inputs["p8_sha256_lf"] != reference["inputs"]["p8_sha256_lf"]:
            raise ValueError("Changed P8 dependency")
        for key, digest in reference["inputs"]["sha256_lf"].items():
            if inputs["sha256_lf"][key] != digest:
                raise ValueError(f"Changed P10 dependency {key}")
        progress = out / "progress.json"
        rows = {}
        if resume:
            saved = json.loads(progress.read_text(encoding="utf-8"))
            if saved["inputs"] != json.loads(json.dumps(inputs)):
                raise ValueError("Inputs changed")
            rows = saved["rows"]
        jobs = {case["scenario"]: i for i, case in enumerate(cases)}
        for name, row in rows.items():
            p10.check(row, "p11", cases[jobs[name]], p10.FULL_STEPS)
        save_json(progress, dict(inputs=inputs, rows=rows))
        # Start longer jobs first to avoid leaving idle workers at the end.
        order = sorted(jobs, key=lambda n: -reference["rl"][jobs[n]]["wall_seconds"])
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(episode, root, entries[jobs[n]]): n for n in order if n not in rows}
            for future in as_completed(futures):
                name = futures[future]
                row = future.result()
                p10.check(row, "p11", cases[jobs[name]], p10.FULL_STEPS)
                rows[name] = row
                save_json(progress, dict(inputs=inputs, rows=rows))
                print(f"{len(rows)}/{len(jobs)} {name} {row['mean_loss']:.8f}", flush=True)
        if fingerprint(root, entries) != inputs:
            raise ValueError("Inputs changed during evaluation")
        result = report([rows[name] for name in jobs])
        save_json(out / "report.json", dict(result, inputs=inputs))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.out.resolve(), args.workers, args.resume)
    print(f"P10 {result['baseline_loss']:.8f}  P11 {result['rl_loss']:.8f}  "
          f"reduction {result['reduction']:.2%}")
    if not result["meets_20_percent"]:
        raise SystemExit(2)
