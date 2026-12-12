"""Fresh P9/P10 comparisons on the pinned enhanced panel, with resumable rows."""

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
from ..p8.evaluate import REFERENCE, runtime_fingerprint, validate_rows, verify_reference
from ..p9.checkpoint import BEST as P9, load_policy as load_p9, parent_digest
from ..p9.experiment import scenarios
from .checkpoint import load_policy

HERE = Path(__file__).resolve().parent
FULL_STEPS = 8641


def manifest():
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    verify_reference(reference)
    return [{**row, "seed": seed} for seed, row in enumerate(reference["scenarios"], reference["seed"])]


def fingerprint(root, entries):
    runtime = runtime_fingerprint(root, [{"source": source, "config_path": config}
                                         for _, source, _, config in entries])
    paths = [P9, HERE / "model.py", HERE / "checkpoint.py",
             HERE.parent / "p9/model.py", HERE.parent / "p9/checkpoint.py"]
    return {
        "runtime": runtime,
        "p8_sha256_lf": parent_digest(),
        "sha256_lf": {p.relative_to(HERE.parent).as_posix():
                      hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                      for p in paths},
    }


def episode(model, root, entry, steps):
    name, source, seed, config = entry
    policy = {"p9": load_p9, "p10": load_policy}[model]()
    start = time.monotonic()
    task = (root, name, None if steps == FULL_STEPS else steps, seed, policy)
    row = rollout_residual(task, config_path=config)
    return dict(row, model=model, source=source, seed=seed, wall_seconds=time.monotonic() - start)


def check(row, model, case, steps):
    full = steps == FULL_STEPS
    required = dict(case, model=model, steps=steps, full_episode=full, terminated=full, truncated=False)
    if any(row.get(k) != v for k, v in required.items()):
        raise ValueError(f"Wrong policy, case, seed, horizon or episode status for {model} {case}")
    validate_rows([row], [row])


def report(baseline, candidate, steps):
    cases = manifest()
    for model, rows in (("p9", baseline), ("p10", candidate)):
        for row, case in zip(rows, cases, strict=True):
            check(row, model, case, steps)
    paired = comparison(baseline, candidate)
    # Avoid a one-ULP rejection at the inclusive 40% boundary.
    before, after = (math.fsum(r["mean_loss"] for r in rows) / len(cases)
                     for rows in (baseline, candidate))
    paired.update(baseline_loss=before, rl_loss=after, delta=after - before)
    # P9 can be idle for the entire prefix of a short diagnostic run.
    if before < 0 or (before == 0 and steps == FULL_STEPS):
        raise ValueError("A positive P9 loss is required for full evaluation")
    target = 0.60 * before
    return dict(paired, steps=steps, num_scenarios=len(cases), target_loss=target,
                reduction=1.0 - after / before if before else None,
                meets_40_percent=steps == FULL_STEPS and after <= target,
                wins=sum(b["mean_loss"] < a["mean_loss"] for a, b in zip(baseline, candidate)))


def evaluate(out, workers, steps, resume):
    root = default_data_root()
    if out.is_relative_to(root):
        raise ValueError("Use an output directory outside the simulator inputs")
    out.mkdir(parents=True, exist_ok=resume)
    with output_writer(out / "report.json"):
        entries = scenarios(root, "full", out / "transfer")
        cases = manifest()
        inputs = fingerprint(root, entries)
        progress = out / "progress.json"
        if resume:
            saved = json.loads(progress.read_text(encoding="utf-8"))
            if saved["inputs"] != json.loads(json.dumps(inputs)) or saved["steps"] != steps:
                raise ValueError("Simulation inputs, policies or horizon changed")
            rows = saved["rows"]
        else:
            rows = {}
        jobs = {f"{model}-{i}": (model, i) for i in range(len(cases)) for model in ("p9", "p10")}
        for key, row in rows.items():
            model, i = jobs[key]
            check(row, model, cases[i], steps)
        save_json(progress, dict(inputs=inputs, steps=steps, rows=rows))
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(episode, model, root, entries[i], steps): key
                       for key, (model, i) in jobs.items() if key not in rows}
            for future in as_completed(futures):
                key = futures[future]
                model, i = jobs[key]
                row = future.result()
                check(row, model, cases[i], steps)
                rows[key] = row
                save_json(progress, dict(inputs=inputs, steps=steps, rows=rows))
                print(f"{len(rows)}/{len(jobs)} {model} {row['scenario']} {row['mean_loss']:.8f}", flush=True)

        if inputs != fingerprint(root, entries):
            raise ValueError("Simulation inputs or policies changed during evaluation")
        result = report([rows[f"p9-{i}"] for i in range(len(cases))],
                        [rows[f"p10-{i}"] for i in range(len(cases))], steps)
        save_json(out / "report.json", dict(result, inputs=inputs))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=FULL_STEPS,
                        help="Shorter diagnostic runs cannot meet the acceptance criterion")
    args = parser.parse_args()
    if not 1 <= args.steps <= FULL_STEPS or args.workers < 1:
        parser.error("Use positive workers and 1 to 8641 steps")
    result = evaluate(args.out.resolve(), args.workers, args.steps, args.resume)
    reduction = "n/a" if result["reduction"] is None else f"{result['reduction']:.2%}"
    print(f"P9 {result['baseline_loss']:.8f}  P10 {result['rl_loss']:.8f}  "
          f"reduction {reduction}  steps {args.steps}")
    if args.steps == FULL_STEPS and not result["meets_40_percent"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
