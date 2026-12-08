"""Train P9 with paired perturbations and evaluate the frozen policy against P8."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np

from ..common.evaluation import comparison, mean_loss, save_json, split_scenarios
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root, discover_scenarios, simulator_working_directory, verify_training_manifest
from ..p8.checkpoint import load_candidate
from ..p8.evaluate import REFERENCE, runtime_fingerprint, validate_rows, verify_reference
from .checkpoint import SIGNATURE, ZERO, load_policy, parent_digest
from .model import HeatingTimingActor

def scenarios(root, panel, transfer_work):
    shipped = discover_scenarios(root)
    verify_training_manifest(root, shipped)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    verify_reference(reference)
    split = split_scenarios(shipped)
    if panel in ("expanded-prefix", "full", "heldout-transfer-warm"):
        from ..common.transfer.benchmark import panel_digest, prepare

        marker = transfer_work / "transfer-panel.sha256"
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != panel_digest():
            sys.path.insert(0, str(root))
            with simulator_working_directory(root):
                prepare(transfer_work)
        if sys.platform == "win32":
            for config in transfer_work.glob("*/*/config.gin"):
                original = config.read_text(encoding="utf-8")
                normalized = original.replace("\\", "/")
                if original != normalized:
                    config.write_text(normalized, encoding="utf-8")
        selected = {row["scenario"] for row in reference["scenarios"]}
        if panel == "heldout-transfer-warm":
            selected = {"building_0501/phoenix_7", "building_0501/singapore_5"}
    elif panel in ("train", "train-warm"):
        climate = "/phoenix_" if panel == "train-warm" else "/fairbanks_"
        selected = {case for case in split["train"] if climate in case}
    else:
        selected = set(split["validation"] + split["test"])
        if panel == "heldout-cold":
            selected = {case for case in selected if "/fairbanks_" in case}
        elif panel == "heldout-phoenix":
            selected = {case for case in selected if "/phoenix_" in case}

    entries = []
    for seed, row in enumerate(reference["scenarios"], reference["seed"]):
        name, source = row["scenario"], row["source"]
        if name not in selected:
            continue
        folder = root / "smart_buildings/training_scenarios" if source == "shipped" else transfer_work
        config = folder / name / "config.gin"
        if not config.is_file():
            raise FileNotFoundError(config)
        entries.append((name, source, seed, config))
    if {entry[0] for entry in entries} != selected or not entries:
        raise ValueError("Selected cases differ from the pinned scenario panel")
    return entries


def run_episode(root, entry, weights, steps, shadow_weights=None):
    name, source, seed, config = entry
    started = time.monotonic()
    p8 = load_candidate()
    policy = HeatingTimingActor(p8, weights) if any(weights) else p8
    shadow = HeatingTimingActor(load_candidate(), shadow_weights) if shadow_weights is not None else None
    row = rollout_residual((root, name, steps, seed, policy), config_path=config, compare_policy=shadow)
    full = steps is None
    if (row["steps"] != (8641 if full else steps) or row["terminated"] != full
            or row["full_episode"] != full or row["truncated"]):
        raise ValueError(f"Incomplete trajectory on {name} with seed {seed}")
    return {**row, "source": source, "seed": seed, "wall_seconds": time.monotonic() - started}


def run_pair(root, entry, weights, steps, baseline=None):
    identical = not any(weights)
    if baseline is None:
        baseline = run_episode(root, entry, ZERO, steps, weights)
        # A deterministic policy that issues exactly the same commands can
        # follow this seeded trajectory. The first difference needs a fresh run.
        identical = baseline.pop("comparison_actions_match")
    if identical:
        candidate = {**baseline, "wall_seconds": 0.0, "reused": True}
    else:
        candidate = {**run_episode(root, entry, weights, steps), "reused": False}
    return baseline, candidate


def paired_jobs(pool, root, entries, weights, steps, workers, cell_budget, archived):
    pending = sorted(((np.load(entry[3].parent / "floor_plan.npy", mmap_mode="r").size, entry)
                      for entry in entries), reverse=True)
    active = {}
    active_cells = 0
    while pending or active:
        for item in pending.copy():
            if len(active) >= workers:
                break
            cells, entry = item
            if active and active_cells + cells > cell_budget:
                continue
            active[pool.submit(run_pair, root, entry, weights, steps, archived.get(entry[0]))] = cells
            active_cells += cells
            pending.remove(item)
        done, _ = wait(active, return_when=FIRST_COMPLETED)
        for job in done:
            active_cells -= active.pop(job)
            yield job.result()


def evaluate_batch(pool, root, entries, candidates, steps, out):
    rows = {name: {} for name in candidates}
    jobs = {pool.submit(run_episode, root, entry, weights, steps): (name, entry[0])
            for name, weights in candidates.items() for entry in entries}
    for future in as_completed(jobs):
        name, scenario = jobs[future]
        row = future.result()
        rows[name][scenario] = row
        save_json(out, {"steps": steps, "candidates": candidates, "rows": rows})
        print(f"{name} {scenario} loss={row['mean_loss']:.8f} in {row['wall_seconds']:.1f}s", flush=True)
    return {name: [cases[entry[0]] for entry in entries] for name, cases in rows.items()}


def checkpoint(out, weights, train_loss, baseline_loss, steps, training_cases):
    save_json(out / "best.json", {
        "signature": SIGNATURE,
        "p8_sha256_lf": parent_digest(),
        "weights": weights,
        "steps": steps,
        "train_loss": train_loss,
        "train_p8_loss": baseline_loss,
        "training_cases": training_cases,
    })


def train(args, pool, root, entries):
    rng = np.random.default_rng(args.seed)
    baseline = evaluate_batch(pool, root, entries, {"p8": ZERO}, args.steps,
                              args.out / "baseline.json")["p8"]
    baseline_loss = mean_loss(baseline)
    best_loss, best_weights = baseline_loss, ZERO
    training_cases = [entry[0] for entry in entries]
    checkpoint(args.out, best_weights, best_loss, baseline_loss, args.steps, training_cases)
    fixed_count = 12 if args.cooling else 8 if args.boiler else 0
    fixed_weights = load_policy(args.start).weights if args.start is not None else ZERO
    fixed_weights = (*fixed_weights, *ZERO)[:fixed_count]
    center = np.array((*fixed_weights, *([0.0] * 4)) if fixed_count else ZERO)
    for update in range(1, args.updates + 1):
        directions = rng.standard_normal((args.directions, 4 if fixed_count else len(ZERO)))
        if fixed_count:
            directions = np.pad(directions, ((0, 0), (fixed_count, 0)))
        candidates = {}
        for i, direction in enumerate(directions):
            candidates[f"plus_{i}"] = tuple(np.clip(center + args.sigma * direction, -3.0, 3.0))
            candidates[f"minus_{i}"] = tuple(np.clip(center - args.sigma * direction, -3.0, 3.0))
        if update > 1 or args.start is not None:
            candidates["center"] = tuple(center)
        batch = evaluate_batch(pool, root, entries, candidates, args.steps,
                               args.out / f"update_{update}.json")
        losses = {}
        for name, rows in batch.items():
            validate_rows(rows, baseline)
            losses[name] = mean_loss(rows)
            if losses[name] < best_loss:
                best_loss, best_weights = losses[name], candidates[name]
        checkpoint(args.out, best_weights, best_loss, baseline_loss, args.steps, training_cases)
        improvement = 1.0 - best_loss / baseline_loss if baseline_loss else 0.0
        print(f"Update {update} training reduction {improvement:.2%}", flush=True)

        return_differences = np.array([losses[f"minus_{i}"] - losses[f"plus_{i}"]
                                       for i in range(args.directions)])
        gradient = np.mean(return_differences[:, None] * directions, axis=0)
        norm = np.linalg.norm(gradient)
        if norm > 0.0:
            anchor = np.array(best_weights) if len(best_weights) == len(center) else center
            center = np.clip(anchor + args.rate * gradient / norm, -3.0, 3.0)


def evaluate(args, pool, root, entries):
    weights = load_policy(args.checkpoint).weights
    steps = None if args.panel in ("full", "heldout-transfer-warm") or args.complete_episodes else args.steps
    protocol_steps = steps or 8641
    inputs = [{"scenario": name, "source": source, "seed": seed, "config_path": str(config)}
              for name, source, seed, config in entries]
    fingerprint = runtime_fingerprint(root, inputs)
    digest = parent_digest()
    archived = {}
    if args.reuse_baseline is not None:
        report = json.loads(args.reuse_baseline.read_text(encoding="utf-8"))
        if (report["panel"] != args.panel or report["steps"] != protocol_steps
                or report["p8_sha256_lf"] != digest
                or json.dumps(report["runtime"], sort_keys=True) != json.dumps(fingerprint, sort_keys=True)):
            raise ValueError("Archived P8 results use different evaluation inputs")
        expected = [(name, source, seed, protocol_steps, steps is None, steps is None, False)
                    for name, source, seed, _ in entries]
        fields = ("scenario", "source", "seed", "steps", "full_episode", "terminated", "truncated")
        rows = report["baseline"]
        if [tuple(row[field] for field in fields) for row in rows] != expected:
            raise ValueError("Archived P8 rows differ from the requested episodes")
        validate_rows(rows, rows)
        archived = {row["scenario"]: row for row in rows}
    pairs = {}
    jobs = paired_jobs(pool, root, entries, weights, steps, args.workers, args.max_concurrent_cells, archived)
    for p8, p9 in jobs:
        pairs[p8["scenario"]] = {"p8": p8, "p9": p9}
        save_json(args.out / "trajectories.json", {"steps": steps, "weights": weights, "pairs": pairs})
        print(f"{p8['scenario']} P8={p8['mean_loss']:.8f} P9={p9['mean_loss']:.8f} "
              f"reused={p9['reused']}", flush=True)
    baseline = [pairs[entry[0]]["p8"] for entry in entries]
    candidate = [pairs[entry[0]]["p9"] for entry in entries]
    validate_rows(candidate, baseline)
    for p8, p9, entry in zip(baseline, candidate, entries, strict=True):
        if p8["seed"] != p9["seed"] or p8["seed"] != entry[2]:
            raise ValueError("Evaluation seed mismatch")
    result = comparison(baseline, candidate)
    before, after = result["baseline_loss"], result["rl_loss"]
    reduction = 1 - after / before if before else 0.0
    paired_changes = {p8["scenario"]: p9["mean_loss"] - p8["mean_loss"]
                      for p8, p9 in zip(baseline, candidate, strict=True)}
    result.update(panel=args.panel, steps=protocol_steps, weights=weights,
                  p8_sha256_lf=digest, runtime=fingerprint, loss_reduction=reduction,
                  meets_30_percent=args.panel == "full" and before > 0 and after <= .7 * before,
                  paired_loss_changes=paired_changes,
                  archived_p8_rows_used=len(archived),
                  paired_baseline_episodes_reused=sum(row["reused"] for row in candidate))
    save_json(args.out / "report.json", result)
    print(f"{args.panel} P8={before:.8f} P9={after:.8f} reduction={reduction:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1728)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--sigma", type=float, default=.65)
    parser.add_argument("--rate", type=float, default=.6)
    parser.add_argument("--seed", type=int, default=2026)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--boiler", action="store_true", help="Fit a light-load boiler trim")
    controls.add_argument("--cooling", action="store_true", help="Fit a light-load warm supply-air reset")
    parser.add_argument("--start", type=Path, help="Hold this checkpoint's earlier weights fixed")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reuse-baseline", type=Path, help="Use P8 rows from a report with identical evaluation inputs")
    parser.add_argument("--panel", choices=("heldout-cold", "heldout-phoenix", "heldout-transfer-warm",
                                           "heldout", "expanded-prefix", "full"), default="heldout")
    parser.add_argument("--complete-episodes", action="store_true", help="Run evaluation cases to termination")
    parser.add_argument("--max-concurrent-cells", type=int, default=1_500_000,
                        help="Limit combined floor-plan grid size for concurrent evaluation cases")
    args = parser.parse_args()
    if (args.workers < 1 or args.max_concurrent_cells < 1 or not 1 <= args.steps <= 8640
            or args.updates < 1 or args.directions < 1
            or not math.isfinite(args.sigma) or args.sigma <= 0 or not math.isfinite(args.rate) or args.rate <= 0):
        parser.error("Invalid training or process settings")
    if args.mode == "evaluate" and args.checkpoint is None:
        parser.error("--checkpoint is required for evaluation")
    if args.mode == "train" and (args.complete_episodes or args.reuse_baseline is not None):
        parser.error("--complete-episodes and --reuse-baseline are for evaluation")
    extra_control = args.boiler or args.cooling
    if (args.start is not None and not extra_control) or (extra_control and args.mode != "train"):
        parser.error("--boiler and --cooling are for training; --start supplies their fixed weights")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    root = default_data_root()
    transfer_work = args.out / "transfer" if args.reuse_baseline is None else args.reuse_baseline.resolve().parent / "transfer"
    panel = ("train-warm" if args.cooling else "train") if args.mode == "train" else args.panel
    entries = scenarios(root, panel, transfer_work)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        runner = train if args.mode == "train" else evaluate
        runner(args, pool, root, entries)


if __name__ == "__main__":
    main()
