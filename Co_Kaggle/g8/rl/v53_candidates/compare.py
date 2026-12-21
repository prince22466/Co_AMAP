"""Paired notebook replay with equal scenario weights and no leaderboard anchoring."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import random
from statistics import fmean
import sys
import time

import numpy as np

from ..common.simulator import default_data_root, simulator_working_directory, validate_action, weighted_losses
from ..p12.evaluate import simulator_seeds
from .harness import LABELS, load_candidate, notebook_path

FULL_STEPS = 8640
COMPONENTS = ("comfort", "energy", "carbon")


def replay(job):
    version, root, config, seed, steps = job
    config_digest = hashlib.sha256(config.read_bytes()).hexdigest()
    random.seed(seed)
    np.random.seed(seed)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    with simulator_working_directory(root), simulator_seeds(root, seed):
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        env = load_hybrid_environment(config)
        try:
            if int(env._num_timesteps_in_episode) != FULL_STEPS:
                raise ValueError(f"Unexpected simulator horizon in {config}")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            spec = env.action_spec()
            policy_type = load_candidate(version).TransferPolicy
            policy = policy_type(create_building_meta_data(env, config.parent), spec)
            obs, _ = env.reset()
            parts = dict.fromkeys(COMPONENTS, 0.0)
            start = time.monotonic()
            commands = hashlib.sha256()
            totals = {}
            previous_counters = {}
            previous_dict = None
            for step in range(1, steps + 1):
                action = validate_action(policy.get_action(obs), spec)
                counters = getattr(policy.actor, "decisions", None)
                if counters is not None:
                    # An invalid-observation fallback can replace the actor's
                    # dictionary. Do not lose earlier interventions on reset.
                    if counters is not previous_dict:
                        previous_counters = {}
                        previous_dict = counters
                    for key, n in counters.items():
                        if isinstance(n, (int, np.integer)):
                            prev = previous_counters.get(key, 0)
                            totals[key] = totals.get(key, 0) + max(0, int(n) - prev)
                            previous_counters[key] = int(n)
                for key in ("continuous_action", "discrete_action"):
                    commands.update(action[key].tobytes())
                obs, reward, terminated, truncated, _ = env.step(action)
                _, response = env.get_reward_info_and_response()
                terms = weighted_losses(
                    response.normalized_productivity_regret,
                    response.normalized_energy_cost,
                    response.normalized_carbon_emission,
                    env.reward_function.weights,
                )
                if not math.isclose(-float(reward), sum(terms.values()), abs_tol=1e-8, rel_tol=1e-7):
                    raise ValueError(f"Score component mismatch at {config}/{step}")
                for key in parts:
                    parts[key] += terms[key]
                if truncated or (terminated and step != steps):
                    raise RuntimeError(f"Simulator stopped early: {config}/{step}")
            if hashlib.sha256(config.read_bytes()).hexdigest() != config_digest:
                raise RuntimeError(f"Scenario configuration changed during replay: {config}")
            means = {k: v / steps for k, v in parts.items()}
            return {
                "version": version,
                "config": (config.relative_to(root).as_posix() if config.is_relative_to(root)
                           else str(config)),
                "config_sha256": config_digest,
                "commands_sha256": commands.hexdigest(),
                "seed": seed,
                "steps": steps,
                "loss": sum(means.values()),
                **means,
                "elapsed_seconds": time.monotonic() - start,
                "actor_counters": totals,
            }
        finally:
            env.close()


def paired_summary(rows):
    by_key = {}
    for row in rows:
        key = (row["config"], row["seed"], row["steps"], row["version"])
        if key in by_key:
            raise ValueError("Duplicate replay")
        by_key[key] = row
    baselines = {key[:3]: row for key, row in by_key.items() if key[-1] == 53}
    if not baselines:
        raise ValueError("Exact V53 is required")
    result = {}
    for version in sorted({row["version"] for row in rows} - {53}):
        matched = {key[:3]: row for key, row in by_key.items() if key[-1] == version}
        if matched.keys() != baselines.keys():
            raise ValueError(f"Unpaired version {version}")
        if any(row["config_sha256"] != baselines[key]["config_sha256"] for key, row in matched.items()):
            raise ValueError(f"Scenario configuration mismatch for version {version}")
        # Average stochastic seeds within a scenario, then weight scenarios equally.
        configs = sorted({key[0] for key in matched})
        metrics = ("loss", *COMPONENTS)
        deltas = {
            k: fmean(fmean(matched[key][k] - baselines[key][k]
                          for key in matched if key[0] == config) for config in configs)
            for k in metrics
        }
        baseline = fmean(fmean(row["loss"] for key, row in baselines.items()
                              if key[0] == config) for config in configs)
        result[str(version)] = {
            "scenarios": len(configs), "pairs": len(matched), "mean_v53_loss": baseline,
            "delta_vs_v53": deltas,
            "relative_loss_delta": deltas["loss"] / baseline if baseline > 0 else None,
            "wins": sum(row["loss"] < baselines[key]["loss"] for key, row in matched.items()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, action="append", required=True, help="path to a config.gin; repeat")
    parser.add_argument("--seed", action="append", type=int, required=True, help="paired occupancy seed; repeat")
    parser.add_argument("--version", type=int, choices=tuple(LABELS), action="append", help="repeat; defaults to all three")
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = default_data_root().resolve()
    cases, target = [x.resolve() for x in args.case], args.out.resolve()
    versions = [53, *(args.version or LABELS)]
    if not 1 <= args.steps <= FULL_STEPS or args.workers < 1:
        parser.error("Choose 1–8,640 steps and at least one worker")
    if any(not 0 <= seed < 2**32 for seed in args.seed):
        parser.error("Use an unsigned 32-bit simulator seed")
    if len(set(cases)) != len(cases) or len(set(args.seed)) != len(args.seed) or len(set(versions)) != len(versions):
        parser.error("Duplicate scenario, seed, or version")
    if any(not c.is_file() for c in cases) or target.exists() or target.is_relative_to(root):
        parser.error("Supply existing configs and a fresh output outside simulator data")
    def hashes():
        return {v: hashlib.sha256(notebook_path(v).read_bytes()).hexdigest() for v in versions}

    notebook_hashes = hashes()
    jobs = [(v, root, c, seed, args.steps) for c in cases for seed in args.seed for v in versions]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(replay, jobs))
    if hashes() != notebook_hashes:
        raise RuntimeError("Submission notebooks changed during replay")
    report = {
        "scope": "local full episodes" if args.steps == FULL_STEPS else "local prefix smoke only",
        "notebook_sha256": notebook_hashes,
        "summary": paired_summary(rows),
        "rows": rows,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
