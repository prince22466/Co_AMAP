"""Train a state-conditioned residual actor, or replay a frozen checkpoint."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sqlite3

import numpy as np

from ..common.evaluation import comparison, mean_loss, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from ..p4.train import rollout
from .learning import policy_step, sample_directions, scenario_batch
from .model import ResidualActor, SIZE


SIGNATURE = "g8.p5.residual-es.v1"
REFERENCES = Path(__file__).resolve().parents[1] / "p4/results/run2_ahu"
EVAL_SEED = 42


def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def output_writer(destination):
    # Hold an OS-backed lock through the existence check and all writes. SQLite
    # releases it on process exit, including a crash, on Windows and POSIX.
    lock_path = destination.with_name(f".{destination.stem}.p5-lock")
    with closing(sqlite3.connect(lock_path, timeout=0)) as connection:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise SystemExit(f"Another P5 process is writing {destination}") from None
            raise
        yield


def evaluate(pool, root, actors, cases, steps, seeds):
    tasks = [(root, case, steps, seed, actor)
             for actor in actors for case, seed in zip(cases, seeds, strict=True)]
    results = iter(pool.map(rollout, tasks) if pool else map(rollout, tasks))
    rows = [[next(results) for _ in cases] for _ in actors]
    for group in rows:
        mean_loss(group)  # Reject a nonfinite simulator return before using it.
    return rows


def decode_actor(raw):
    saved = json.loads(raw)
    if saved["signature"] != SIGNATURE:
        raise ValueError("Invalid P5 checkpoint")
    return ResidualActor(tuple(saved["weights"])), saved


def load_actor(path):
    raw = path.read_bytes()
    actor, saved = decode_actor(raw)
    return actor, saved, hashlib.sha256(raw).hexdigest()


def checkpoint(weights, update, rows, origin="training"):
    return {"signature": SIGNATURE, "weights": list(weights), "update": update,
            "validation_loss": mean_loss(rows), "validation_steps": rows[0]["steps"], "origin": origin}


def score(split, anchor, selected):
    report = {"split": split, "seed": EVAL_SEED, "vs_p4": comparison(anchor, selected)}
    if anchor[0]["steps"] != 864:
        return report
    path = REFERENCES / f"evaluation_{split}_864steps.json"
    raw = path.read_bytes()
    archive = json.loads(raw)
    if (archive["split"], archive["seed"], archive["full"]) != (split, EVAL_SEED, False):
        raise ValueError("Incompatible P3 benchmark metadata")
    paired = comparison(archive["rl"], anchor)
    # An archived P3 comparison is meaningful only if this installation can
    # reproduce the original P4 control on the same scenarios.
    for old, live in zip(paired["baseline"], paired["rl"]):
        if not np.isclose(old["mean_loss"], live["mean_loss"], atol=1e-8, rtol=1e-6):
            raise ValueError(f"P4 reference mismatch for {old['scenario']}/mean_loss")
        for key in ("comfort", "energy", "carbon"):
            if not np.isclose(old["loss_components"][key], live["loss_components"][key],
                              atol=1e-8, rtol=1e-6):
                raise ValueError(f"P4 reference mismatch for {old['scenario']}/{key}")
    vs_p3 = comparison(archive["paired_p3"]["baseline"], selected)
    p3, p5 = vs_p3["baseline_loss"], vs_p3["rl_loss"]
    return dict(report, reference_sha256=hashlib.sha256(raw).hexdigest(),
                vs_p3=vs_p3, reduction_vs_p3=1 - p5 / p3, target_loss=.85 * p3,
                meets_15_percent=p5 <= .85 * p3, below_001=p5 < .01)


def train(args, pool, root, groups):
    state_path = args.out / "history.json"
    config = dict(seed=args.seed, directions=args.directions, sigma=args.sigma,
                  learning_rate=args.learning_rate, train_steps=args.train_steps,
                  eval_steps=args.eval_steps, validate_every=args.validate_every,
                  split=groups, data_root=str(root))
    validation = groups["validation"]
    eval_seeds = range(EVAL_SEED, EVAL_SEED + len(validation))
    if args.resume:
        state = read_json(state_path)
        if state["signature"] != SIGNATURE or state["config"] != config:
            raise ValueError("Resume requires the same run configuration and data")
    else:
        print(f"Replaying P4 initialization on {len(validation)} validation cases...", flush=True)
        anchor, = evaluate(pool, root, [ResidualActor()], validation, args.eval_steps, eval_seeds)
        initial = checkpoint(ResidualActor().weights, 0, anchor, "p4")
        initial_rows = anchor
        initial_digest = None
        if args.init_checkpoint:
            actor, _, initial_digest = load_actor(args.init_checkpoint)
            if any(actor.weights):
                trial, = evaluate(pool, root, [actor], validation, args.eval_steps, eval_seeds)
                if mean_loss(trial) < initial["validation_loss"]:
                    initial = checkpoint(actor.weights, 0, trial, "init_checkpoint")
                    initial_rows = trial
        state = {"signature": SIGNATURE, "config": config, "anchor": anchor,
                 "current_weights": initial["weights"], "best": initial, "updates": [],
                 "init_checkpoint_sha256": initial_digest,
                 "best_evaluation": score("validation", anchor, initial_rows)}
        save_json(state_path, state)
    if len(state["updates"]) > args.updates:
        raise ValueError("--updates is the total update count, including completed updates")
    # history.json is authoritative if interrupted between the two atomic writes.
    save_json(args.out / "best.json", state["best"])
    print(f"Starting at update {len(state['updates'])}, best validation "
          f"{state['best']['validation_loss']:.8f}", flush=True)
    for update in range(len(state["updates"]) + 1, args.updates + 1):
        rng = np.random.default_rng([args.seed, update, 5])
        cases = scenario_batch(groups["train"], update, args.seed)
        seeds = rng.integers(0, 2**31, size=len(cases)).tolist()
        weights = np.asarray(state["current_weights"])
        directions = sample_directions(rng, args.directions)
        actors = [ResidualActor(tuple(weights + sign * args.sigma * d))
                  for d in directions for sign in (1, -1)]
        print(f"update={update} rolling out {len(actors)} perturbations x {len(cases)} cases "
              f"x {args.train_steps} steps", flush=True)
        rows = evaluate(pool, root, actors, cases, args.train_steps, seeds)
        losses = np.array([[row["mean_loss"] for row in group] for group in rows])
        next_weights = policy_step(weights, directions, losses[::2], losses[1::2],
                                   args.sigma, args.learning_rate)
        paired_delta = losses[::2] - losses[1::2]
        signal_pairs = int(np.count_nonzero(np.abs(paired_delta) > 1e-12))
        step_norm = float(np.linalg.norm(next_weights - weights))
        record = {"update": update, "scenarios": cases, "seeds": seeds,
                  "signal_pairs": signal_pairs, "weight_step_norm": step_norm,
                  "perturbations": [{"direction": d.tolist(), "plus": plus, "minus": minus}
                                    for d, plus, minus in zip(directions, rows[::2], rows[1::2])],
                  "weights": next_weights.tolist()}
        if update % args.validate_every == 0 or update == args.updates:
            if record["weights"] == state["best"]["weights"]:
                candidate = state["best_evaluation"]["vs_p4"]["rl"]
            else:
                candidate, = evaluate(pool, root, [ResidualActor(tuple(next_weights))],
                                      validation, args.eval_steps, eval_seeds)
            record["validation"] = candidate
            if mean_loss(candidate) < state["best"]["validation_loss"]:
                state["best"] = checkpoint(next_weights, update, candidate)
                state["best_evaluation"] = score("validation", state["anchor"], candidate)
        state["current_weights"] = next_weights.tolist()
        state["updates"].append(record)
        save_json(state_path, state)
        save_json(args.out / "best.json", state["best"])
        val = f"{mean_loss(record['validation']):.8f}" if "validation" in record else "pending"
        print(f"update={update} signal_pairs={signal_pairs}/{paired_delta.size} "
              f"weight_step={step_norm:.6f} perturbation_mean={losses.mean():.8f} validation={val} "
              f"best={state['best']['validation_loss']:.8f} "
              f"(update {state['best']['update']})", flush=True)

    best = state["best_evaluation"]
    if "vs_p3" in best:
        print(f"Best validation reduction vs P3={best['reduction_vs_p3']:.2%}, "
              f"delta vs P4={best['vs_p4']['delta']:+.8f}, "
              f"below 0.01={best['below_001']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--init-checkpoint", type=Path, help="Seed a new run from a trained P5 actor")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--train-steps", type=int, default=864)
    parser.add_argument("--eval-steps", type=int, default=864)
    parser.add_argument("--validate-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42,
                        help="Training seed. Benchmark replays always use seeds 42–46.")
    parser.add_argument("--sigma", type=float, default=.18)
    parser.add_argument("--learning-rate", type=float, default=.35)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (not 1 <= args.directions <= SIZE or min(args.workers, args.updates, args.validate_every) < 1
            or not (1 <= args.train_steps <= 8640 and 1 <= args.eval_steps <= 8640)
            or not all(np.isfinite(v) and v > 0 for v in (args.learning_rate, args.sigma))
            or args.seed < 0 or (args.split == "test" and not args.checkpoint)):
        parser.error("Check training ranges; test requires --checkpoint")
    root = args.data_root.resolve()
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    groups = split_scenarios(scenarios)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"evaluation_{args.split}_{args.eval_steps}steps.json"
    history = args.out / "history.json"
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with output_writer(dest if args.checkpoint else history), ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        if args.checkpoint and dest.exists():
            parser.error(f"Output already exists: {dest}")
        if args.resume and not history.is_file():
            parser.error("No saved history in --out. If initialization was interrupted, "
                         "repeat the original training command.")
        if not args.checkpoint and not args.resume and (history.exists() or (args.out / "best.json").exists()):
            parser.error("Existing run; choose a new directory or --resume")
        if not args.checkpoint:
            train(args, pool, root, groups)
            return
        actor, saved, digest = load_actor(args.checkpoint)
        actors = list(dict.fromkeys([ResidualActor(), actor]))
        cases = groups[args.split]
        rows = evaluate(pool, root, actors, cases, args.eval_steps,
                        range(EVAL_SEED, EVAL_SEED + len(cases)))
        report = score(args.split, rows[0], rows[-1])
        report.update(checkpoint_sha256=digest, update=saved["update"])
        save_json(dest, report)
        print(f"{args.split} loss={report['vs_p4']['rl_loss']:.8f} "
              f"delta_vs_p4={report['vs_p4']['delta']:+.8f}", flush=True)
        if "vs_p3" in report:
            print(f"P3 reduction={report['reduction_vs_p3']:.2%} "
                  f"target={report['target_loss']:.8f}", flush=True)


if __name__ == "__main__":
    main()
