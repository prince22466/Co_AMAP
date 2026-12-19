"""Fit a building-grain P24 donor bank from explicit P23 training rollouts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform

import numpy as np

from ..common.evaluation import SPLIT
from ..common.simulator import default_data_root
from .prior import DonorBank, PARAMS, fingerprint


class Recorder:
    """Read the P23 post-observation estimator; never look at actions/rewards later."""

    def __init__(self, min_step):
        from ..p23.checkpoint import load_policy

        self.policy = load_policy()
        self.plan = None
        self.response = None
        self.initial_gain = None
        self.previous = None
        self.samples = 0
        self.step = 0
        self.min_step = min_step
        self.snapshots = []

    def apply(self, baseline, obs, nominal):
        action = self.policy.apply(baseline, obs, nominal)
        self.step += 1
        response = self.policy.response
        if response is None:
            return action

        if response is not self.response:
            self.response = response
            self.initial_gain = response.gain.copy()
            self.previous = None
            self.plan = fingerprint(baseline, [z for u in baseline.ahus for z in u["zones"]])

        logits = (response.regret.min(axis=0) - response.regret) / response.SIGMA_INIT
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=0)
        values = np.array([
            np.median(response.gain / self.initial_gain),
            np.median(response.memory),
            np.median(response.ua_env),
            np.median(response.slab_coupling),
        ])
        if self.previous is not None and np.max(np.abs(values - self.previous)) > 1e-10:
            self.samples += 1
        self.previous = values
        # The first third is burn-in. Repeated snapshots reduce sensitivity
        # to a single final reading or extreme room.
        if self.step >= self.min_step and self.step % 6 == 0:
            self.snapshots.append((values, probabilities.mean(axis=1)))
        return action

    def summary(self):
        if self.plan is None or not self.snapshots or not self.samples:
            raise ValueError("No usable geometry and thermal-response evidence")
        params = np.median([s[0] for s in self.snapshots], axis=0)
        weights = np.mean([s[1] for s in self.snapshots], axis=0)
        return {
            **asdict(self.plan),
            "parameters": {
                key: float(np.clip(v, lo, hi))
                for (key, (_, lo, hi)), v in zip(PARAMS.items(), params, strict=True)
            },
            "model_weights": weights.tolist(),
            "samples": self.samples,
        }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_case(job):
    from ..common.residual_rollout import rollout_residual
    from ..p12.evaluate import simulator_seeds

    root, row, steps, seed = job
    case = row["scenario"]
    recording = Recorder(max(12, steps // 3))
    config = root / "smart_buildings/training_scenarios" / case / "config.gin"
    with simulator_seeds(root, seed) as seeds:
        rollout_residual((root, case, steps, row["seed"], recording), config_path=config)
    return {
        **recording.summary(),
        "building": case.split("/")[0],
        "scenario": case,
        "seed": row["seed"],
        "simulator_seeds": seeds,
        "steps": steps,
        "config_sha256": sha(config),
    }


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["building"]].append(row)
    result = []
    for building, cases in sorted(grouped.items()):
        first = cases[0]
        if any((row["layout_id"], row["features"]) != (first["layout_id"], first["features"])
               for row in cases):
            raise ValueError(f"Geometry/metadata changed between donor cases for {building}")
        # Equal weight by case, then one vote per building during matching.
        result.append({
            "building": building,
            "layout_id": first["layout_id"],
            "features": first["features"],
            "parameters": {k: float(np.median([row["parameters"][k] for row in cases]))
                           for k in PARAMS},
            "model_weights": np.mean([row["model_weights"] for row in cases], axis=0).tolist(),
            "samples": int(np.median([row["samples"] for row in cases])),
            "cases": sorted(row["scenario"] for row in cases),
        })
    return result


def donor_cases(manifest, requested):
    train = {f"building_train_{n}" for n in SPLIT["train"]}
    eligible = {row["scenario"]: row for row in manifest if row["source"] == "shipped"
                and row["scenario"].split("/", 1)[0] in train}
    if len(set(requested)) != len(requested):
        raise ValueError("List each donor case once")
    if set(requested) - eligible.keys():
        raise ValueError(f"Outside the shipped training split: {sorted(set(requested) - eligible.keys())}")
    return [eligible[case] for case in sorted(requested)]


def fit(root, requested, steps, seed, workers):
    from ..p10.evaluate import manifest

    rows = donor_cases(manifest(), requested)
    if not 48 <= steps <= 8640 or not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Set steps in [48, 8640], a uint32 simulator seed, and at least one worker")
    jobs = [(root, row, steps, seed) for row in rows]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        cases = []
        for result in pool.map(fit_case, jobs):
            cases.append(result)
            print(result["scenario"], "parameter-update steps:", result["samples"], flush=True)
    here = Path(__file__).resolve().parent
    source_files = ("p23/model.py", "p24/fit_prior.py", "p24/prior.py", "common/residual_rollout.py")
    payload = {
        "schema_version": 1,
        "method": "P23 causal response observer, case then building aggregation",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_sha256": {name: sha(here.parent / name) for name in source_files},
        "donors": aggregate(cases),
        "replays": cases,
    }
    DonorBank(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="Shipped training case; repeat")
    parser.add_argument("--out", type=Path, required=True, help="New donor-bank JSON path")
    parser.add_argument("--steps", type=int, default=432)
    parser.add_argument("--simulator-seed", type=int, default=384271)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = default_data_root()
    if args.out.resolve().is_relative_to(root) or args.out.exists():
        parser.error("Choose a new output file outside the simulator inputs")
    payload = fit(root, args.case, args.steps, args.simulator_seed, args.workers)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
