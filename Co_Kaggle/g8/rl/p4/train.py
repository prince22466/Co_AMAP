"""P4: episodic policy search over bounded V23 supply-air residuals."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

from ..common.evaluation import assert_initial_parity, comparison, save_json, split_scenarios
from ..p0.benchmark import default_data_root, discover_scenarios, verify_training_manifest
from ..p0.controllers import load_controller, validate_action
from ..p0.metrics import weighted_losses
from ..p0.runner import simulator_working_directory
from .model import COMPACT_POLICIES, FIXED_CONTROL, POLICIES, Residual, select_policy

SIGNATURE = "g8.p4.v23.sat-residual.v1"


@lru_cache(maxsize=1)
def controller_type():
    return load_controller(23)


def rollout(task):
    root, scenario, steps, seed, policy = task
    cache = Path(tempfile.gettempdir()) / "g8_rl_p4_cache" / str(os.getpid())
    for name in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        directory = cache / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(directory))
    random.seed(seed)
    np.random.seed(seed)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = root / "smart_buildings" / "training_scenarios" / scenario / "config.gin"
    with simulator_working_directory(root):
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0  # Same gateway parity as P3.
        try:
            spec = env.action_spec()
            baseline = controller_type()(create_building_meta_data(env, config.parent), spec)
            obs, _ = env.reset()
            configured = int(env._num_timesteps_in_episode)
            if configured != 8640:
                raise ValueError("Unexpected simulator horizon")
            limit = steps if steps is not None else configured + 2
            parts = dict.fromkeys(("comfort", "energy", "carbon"), 0.0)
            loss = 0.0
            changed = 0
            for step in range(1, limit + 1):
                nominal = baseline.get_action(obs)
                action = policy.apply(baseline, obs, nominal)
                changed += int(not np.array_equal(nominal["continuous_action"],
                                                  action["continuous_action"]))
                obs, reward, terminated, truncated, _ = env.step(validate_action(action, spec))
                _, response = env.get_reward_info_and_response()
                weighted = weighted_losses(response.normalized_productivity_regret,
                                           response.normalized_energy_cost,
                                           response.normalized_carbon_emission,
                                           env.reward_function.weights)
                if not math.isclose(-float(reward), sum(weighted.values()),
                                    abs_tol=1e-8, rel_tol=1e-7):
                    raise ValueError(f"Reward mismatch: {scenario}/{step}")
                loss -= float(reward)
                for key in parts:
                    parts[key] += weighted[key]
                if terminated or truncated:
                    break
            if ((steps is None and (not terminated or step < configured))
                    or (steps is not None and step != steps)
                    or (terminated and step < configured)):
                raise ValueError(f"Incomplete evaluation: {scenario}/{step}")
            return {"scenario": scenario, "steps": step, "mean_loss": loss / step,
                    "full_episode": bool(terminated and step >= configured),
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "modified_steps": changed, "profile_steps": [step - changed, changed],
                    "loss_components": {k: v / step for k, v in parts.items()}}
        finally:
            env.close()


def evaluate(pool, root, scenarios, steps, seed, policies):
    policies = tuple(dict.fromkeys(policies))
    jobs = [(root, s, steps, seed + i, p) for p in policies
            for i, s in enumerate(scenarios)]
    results = map(rollout, jobs) if pool is None else pool.map(rollout, jobs)
    rows = {}
    for p in policies:
        rows[p] = [next(results) for _ in scenarios]
        print(f"{p}: {np.mean([r['mean_loss'] for r in rows[p]]):.10f}", flush=True)
    return rows


def read_train_cache(path, groups, steps, seed):
    """Check cached same-seed training-only comparisons before reuse."""
    cached = json.loads(path.read_text(encoding="utf-8"))
    if cached["steps"] != steps or cached["seed"] != seed:
        raise ValueError("Cached horizon or seed differs")
    scenarios = cached["scenarios"]
    buildings = {s.split("/")[0] for s in scenarios}
    climates = {s.split("/")[1].rsplit("_", 1)[0] for s in scenarios}
    if (len(scenarios) != len(set(scenarios)) or len(climates) != 5
            or len(buildings) != 4 or not set(scenarios) <= set(groups["train"])):
        raise ValueError("Cache does not cover the four train buildings and five climates")
    rows = {p: cached[name] for p, name in ((POLICIES[0], "baseline"), (FIXED_CONTROL, "fixed"))}
    for r in rows.values():
        if [(x["scenario"], x["steps"]) for x in r] != [(s, steps) for s in scenarios]:
            raise ValueError("Cached rollouts are not paired")
    comparison(rows[POLICIES[0]], rows[FIXED_CONTROL])
    return scenarios, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=default_data_root())
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=864)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--train-cache", type=Path, help="Reuse paired V23/−1 K training rollouts for compact search")
    ap.add_argument("--p3-evaluation", type=Path, help="Optional paired P3 evaluation JSON")
    args = ap.parse_args()
    if not (1 <= args.steps <= 8640 and args.workers >= 1 and 0 <= args.seed < 2**32 - 20):
        ap.error("Invalid steps, workers or seed")
    if not args.checkpoint and (args.full or args.p3_evaluation or args.split != "validation"):
        ap.error("Independent evaluations require --checkpoint")
    if args.checkpoint and args.train_cache:
        ap.error("--train-cache is for fitting only")
    root = args.data_root.resolve()
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    groups = split_scenarios(scenarios)
    args.out.mkdir(parents=True, exist_ok=True)
    steps = None if args.full else args.steps
    dest = (args.out / f"evaluation_{args.split}_{'full' if args.full else f'{steps}steps'}.json"
            if args.checkpoint else args.out / "best.json")
    if dest.exists() or (not args.checkpoint and (args.out / "history.json").exists()):
        ap.error("Output exists; use a new --out")
    # Avoid oversubscribing BLAS on CPU-based simulator workers.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    pool = (ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
            if args.workers > 1 else None)
    try:
        if not args.checkpoint:
            policies = COMPACT_POLICIES if args.train_cache else POLICIES
            training, rows = (read_train_cache(args.train_cache, groups, steps, args.seed)
                              if args.train_cache else (groups["train"], {}))
            rows.update(evaluate(pool, root, training, steps, args.seed,
                                 (p for p in policies if p not in rows)))
            policy, losses = select_policy(rows, training, policies)
            save_json(args.out / "history.json", {
                "signature": SIGNATURE, "seed": args.seed, "steps": steps,
                "split": groups, "training_scenarios": training,
                "train_cache_sha256": (hashlib.sha256(args.train_cache.read_bytes()).hexdigest()
                                       if args.train_cache else None),
                "training": [{"policy": asdict(p), "mean_loss": losses[p], "scenarios": rows[p]}
                             for p in policies],
            })
            # Freeze the train-selected policy before any validation or test score.
            save_json(dest, {"signature": SIGNATURE, "policy": asdict(policy),
                             "train_steps": steps, "train_seed": args.seed,
                             "train_loss": losses[policy]})
            print(f"Selected {policy} from training rewards only.", flush=True)
            return

        raw = args.checkpoint.read_bytes()
        state = json.loads(raw)
        if state.get("signature") != SIGNATURE:
            ap.error("Invalid P4 checkpoint signature")
        policy = Residual(**state["policy"])
        if policy not in POLICIES:
            ap.error("Checkpoint policy is outside the P4 policy family")
        selected = groups[args.split]
        base = POLICIES[0]
        rows = evaluate(pool, root, selected, steps, args.seed, (base, policy, FIXED_CONTROL))
        report = comparison(rows[base], rows[policy])
        report.update(split=args.split, full=args.full, seed=args.seed,
                      policy=asdict(policy), checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                      fixed_control=comparison(rows[base], rows[FIXED_CONTROL]))
        if args.p3_evaluation:
            p3 = json.loads(args.p3_evaluation.read_text(encoding="utf-8"))
            if (p3.get("split"), p3.get("full"), p3.get("seed")) != (
                args.split, args.full, args.seed
            ):
                ap.error("P3 evaluation split, horizon or seed is incompatible")
            assert_initial_parity(comparison(rows[base], p3["baseline"]))
            report["paired_p3"] = comparison(p3["rl"], rows[policy])
        save_json(dest, report)
    finally:
        if pool is not None:
            pool.shutdown()


if __name__ == "__main__":
    main()
