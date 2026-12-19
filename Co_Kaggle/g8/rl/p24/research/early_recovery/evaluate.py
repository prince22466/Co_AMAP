"""Reproducible, one-arm 864-step P24 cold-recovery development replay."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
from pathlib import Path
import struct
from unittest.mock import patch

from ...benchmark import fingerprint
from ....common.residual_rollout import rollout_residual
from ....common.simulator import default_data_root, weighted_losses
from ....p10.evaluate import manifest
from ....p12.evaluate import simulator_seeds
from ....p20.checkpoint import load_policy as load_p20
from ....p23.checkpoint import load_policy as load_p23
from ..shared_plant.inventory import inventory_kwh
from ..shared_plant.replay_support import Phase, peak_temp, sha

CASES = {"b2": "building_train_2/fairbanks_2", "b7": "building_train_7/fairbanks_7"}
SEED = 184271
STEPS = 864
# Both Gin episodes start at 06:00 local on Sunday. The first early decision
# is Mon 04:40 (interval starts 04:40 and ends 04:45), not a 04:40 reward.
PARTITIONS = {
    "before_first_lead": (1, 272),
    "first_lead": (273, 276),
    "first_regular_recovery": (277, 288),
    "first_scheduled_3h": (289, 324),
    "followthrough_to_next_lead": (325, 560),
    "second_lead": (561, 564),
    "second_regular_recovery": (565, 576),
    "second_scheduled_3h": (577, 612),
    "followthrough_to_third_lead": (613, 848),
    "third_lead": (849, 852),
    "third_regular_recovery": (853, STEPS),
}
PHASES = {"all": (1, STEPS), **PARTITIONS}
BOUNDARIES = frozenset([1, 432, *(end for _, end in PARTITIONS.values())])
SEED_KEYS = ("occupancy", "convection")
COMPONENTS = ("comfort", "energy", "carbon")


def phase_names(tick):
    return [name for name, (first, last) in PHASES.items() if first <= tick <= last]


def stamp(root, item, cfg):
    stamps = fingerprint(root, [item], {item["scenario"]: cfg})
    # The helper's runtime digest is checkout-path sensitive; we compare only
    # receipts within the same checkout.
    return hashlib.sha256(json.dumps(stamps, sort_keys=True).encode()).hexdigest()


class Meter:
    """Observes actual solve output; never invokes the state-advancing tank getter."""

    def __init__(self, actor, capture_steps=False):
        self.actor = actor
        self.tick = 0
        self.day = None
        self.sim = None
        self.weights = None
        self.open_solve = False
        self.coil_w = {}
        self.phases = {name: Phase() for name in PHASES}
        self.coil = dict.fromkeys(PHASES, 0.0)
        self.scheduled = {name: Counter() for name in PHASES}
        self.actions = {name: hashlib.sha256() for name in PHASES}
        self.reward_digests = {name: hashlib.sha256() for name in PHASES}
        self.boundaries = {}
        self.windows_utc = {}
        self.capture_steps = capture_steps
        self.raw_steps = []

    def apply(self, baseline, obs, nominal):
        self.tick += 1
        self.active_phases = phase_names(self.tick)
        self.day = baseline.comfort
        now, soon = (baseline._value(obs, baseline.fields.get(key)) >= 0.5
                     for key in ("comfort_mode_now", "comfort_mode_soon"))
        self.mode = ("scheduled" if now else "scheduled_soon" if soon else "off")
        action = self.actor.apply(baseline, obs, nominal)
        blob = b"".join(action[k].tobytes() for k in ("continuous_action", "discrete_action"))
        self.action_tick_sha256 = hashlib.sha256(blob).hexdigest()
        for name in self.active_phases:
            self.actions[name].update(blob)
            self.scheduled[name][self.mode] += 1
        return action

    def hook_env(self, original):
        def read(*args, **kwargs):
            env = original(*args, **kwargs)
            # RewardResponse protobuf weights are float32. Reproduce the actual
            # scorer's terms using its Python weights, as rollout_residual does.
            self.weights = dict(env.reward_function.weights)
            return env
        return read

    def hook_solve(self, original):
        def read(sim, *args, **kwargs):
            self.sim = sim
            self.coil_w.clear()
            self.open_solve = True
            try:
                return original(sim, *args, **kwargs)
            finally:
                self.open_solve = False
        return read

    def hook_reheat(self, original):
        def read(vav, supply, water):
            out = original(vav, supply, water)
            if self.open_solve:
                key = vav.device_id()
                if key in self.coil_w:
                    raise ValueError(f"VAV recomputed during solve: {key}")
                self.coil_w[key] = float(out)
            return out
        return read

    def observe(self, info, response):
        if not self.coil_w:
            raise ValueError("Missing simulator reheat telemetry")
        duration = ((info.end_timestamp.seconds - info.start_timestamp.seconds) +
                    (info.end_timestamp.nanos - info.start_timestamp.nanos) / 1e9)
        if duration != 300:
            raise ValueError(f"Expected 5-minute steps, got {duration} s")
        weighted = weighted_losses(
            response.normalized_productivity_regret, response.normalized_energy_cost,
            response.normalized_carbon_emission,
            self.weights,
        )
        if not all(math.isfinite(x) and x >= 0 for x in weighted.values()):
            raise ValueError("Missing or invalid simulator score component")
        zones = list(info.zone_reward_infos.values())
        counts = Counter({"steps": 1, "occupied_zone_steps": 0, "occupied_no_airflow_steps": 0,
                          **{f"occupied_zone_steps_gt_{d}k": 0 for d in (1, 3, 5)}})
        peak = 0.0
        for z in zones:
            if z.average_occupancy <= 0.0:
                continue
            t = z.zone_air_temperature
            gap = max(0.0, z.heating_setpoint_temperature - t, t - z.cooling_setpoint_temperature)
            peak = max(peak, gap)
            counts["occupied_zone_steps"] += 1
            counts["occupied_no_airflow_steps"] += int(z.air_flow_rate <= 1e-8)
            for d in (1, 3, 5):
                counts[f"occupied_zone_steps_gt_{d}k"] += int(gap > d)
        kwh = math.fsum(self.coil_w.values()) / 12000.0
        reward_blob = struct.pack("<5d", *(weighted[k] for k in COMPONENTS), kwh, peak)
        for name in self.active_phases:
            self.phases[name].observe(info, weighted, counts, peak)
            self.coil[name] += kwh
            self.reward_digests[name].update(reward_blob)
            start, end = info.start_timestamp.ToJsonString(), info.end_timestamp.ToJsonString()
            if name not in self.windows_utc:
                self.windows_utc[name] = [start, end]
            else:
                self.windows_utc[name][1] = end
        if self.capture_steps:
            self.raw_steps.append({
                "tick": self.tick, "mode": self.mode, "loss_components": weighted,
                "modeled_coil_net_kwh": kwh, "max_occupied_comfort_gap_k": peak,
                "action_sha256": self.action_tick_sha256,
            })
        if self.tick in BOUNDARIES:
            tank = self.sim.hvac.hot_water_system._heat_source
            self.boundaries[str(self.tick)] = {
                "end_timestamp": info.end_timestamp.ToJsonString(),
                "thermal_inventory_above_294k": inventory_kwh(self.sim),
                "cached_tank_temperature_k": float(tank._current_temperature),
                "room_temperature_metrics_vs_day_band": peak_temp(zones, self.day),
            }

    def report(self, row):
        output = {}
        for name, phase in self.phases.items():
            first, last = PHASES[name]
            rec = phase.report()
            if rec["steps"] != last - first + 1:
                raise ValueError(f"Incomplete replay window {name}")
            if any(x is None for x in rec["simulator_energy_kwh"].values()):
                raise ValueError(f"Unavailable simulator energy in {name}")
            output[name] = {
                **rec, "modeled_coil_net_kwh": self.coil[name],
                "actions_sha256": self.actions[name].hexdigest(),
                "reward_and_coil_sha256": self.reward_digests[name].hexdigest(),
                "controller_schedule_step_counts": dict(self.scheduled[name]),
                "step_range_inclusive": [first, last],
                "utc_time_range": self.windows_utc[name],
            }
        for key, actual in row["loss_components"].items():
            if not math.isclose(output["all"]["weighted_loss_components"][key], actual,
                                rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Diagnostic loss mismatch {key}")
        return output


def evaluate(case, arm, seed, *, actor_spec=None, capture_steps=False):
    """One rollout per process; Gin configuration and seed patches are global."""
    root = default_data_root()
    item = next(c for c in manifest() if c["scenario"] == CASES[case] and c["source"] == "shipped")
    cfg = root / "smart_buildings/training_scenarios" / item["scenario"] / "config.gin"
    candidate_sources = {}
    if arm == "p20":
        actor = load_p20()
    elif arm == "p23":
        actor = load_p23()
    else:
        if not actor_spec:
            raise ValueError("--actor module:name is required for candidate")
        module_name, loader = actor_spec.split(":", 1)
        module = importlib.import_module(module_name)
        path = Path(module.__file__).resolve()
        # Hash all adjacent local research modules, except tests. Include
        # explicit extra source declarations when candidate imports siblings
        # from a different directory.
        paths = {path, *(p.resolve() for p in path.parent.glob("*.py")
                         if not p.name.startswith("test_"))}
        paths.update(Path(p).resolve() for p in getattr(module, "SOURCE_PATHS", ()))
        if len(set(p.name for p in paths)) != len(paths):
            raise ValueError("Candidate dependency file basenames are not unique")
        candidate_sources = {p.name: sha(p) for p in sorted(paths)}
        actor = getattr(module, loader)()
    before = stamp(root, item, cfg)
    eval_sha = sha(Path(__file__))
    meter = Meter(actor, capture_steps)
    print("START", arm, item["scenario"], STEPS, seed, flush=True)
    with simulator_seeds(root, seed) as seeds:
        from smart_buildings import evaluate as kit
        from smart_buildings.smart_control.simulator.simulator_flexible_floor_plan import (
            SimulatorFlexibleGeometries,
        )
        from smart_buildings.smart_control.simulator.vav import Vav

        solve_name = "execute_step_sim"
        reheat_name = "compute_reheat_energy_rate"
        with (
            patch.object(kit, "load_hybrid_environment", meter.hook_env(kit.load_hybrid_environment)),
            patch.object(SimulatorFlexibleGeometries, solve_name,
                         meter.hook_solve(getattr(SimulatorFlexibleGeometries, solve_name))),
            patch.object(Vav, reheat_name, meter.hook_reheat(getattr(Vav, reheat_name))),
        ):
            row = rollout_residual(
                (root, item["scenario"], STEPS, item["seed"], meter),
                config_path=cfg, observe_reward=meter.observe,
            )
    if (row["terminated"] or row["truncated"] or row["full_episode"]
            or row["steps"] != STEPS or list(seeds.get(k) for k in SEED_KEYS)
            != [seed, (seed + 1) % (2**32)] or not math.isfinite(row["mean_loss"])):
        raise ValueError("Invalid episode status or unverified simulator seeds")
    if stamp(root, item, cfg) != before or eval_sha != sha(Path(__file__)):
        raise ValueError("Policy or simulator inputs changed during replay")
    if candidate_sources and {p.name: sha(p) for p in sorted(paths)} != candidate_sources:
        raise ValueError("Candidate source changed during replay")
    return {
        **row, "arm": arm, "case": case, "meter": "stock",
        "scope": "two Fairbanks development cases, stock simulator, one explicit seed pair",
        "scenario_seed": item["seed"], "simulator_seeds": seeds,
        "config_sha256": sha(cfg), "runtime_and_controller_fingerprint": before,
        "evaluator_sha256": eval_sha,
        "candidate_source_sha256": candidate_sources,
        "phases": meter.report(row), "boundaries": meter.boundaries,
        "recovery_requests": getattr(actor, "recovery_requests", []),
        "recovery_counts": dict(getattr(actor, "recovery_counts", {})),
        **({"raw_steps": meter.raw_steps} if capture_steps else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("p20", "p23", "candidate"), required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--actor")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--capture-steps", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    receipt = evaluate(args.case, args.arm, args.seed, actor_spec=args.actor,
                       capture_steps=args.capture_steps)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, allow_nan=False, sort_keys=True, indent=2)
        file.write("\n")
    print("RESULT", args.case, args.arm, receipt["mean_loss"], receipt["loss_components"], flush=True)


if __name__ == "__main__":
    main()
