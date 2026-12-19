"""Preregistered B7/Fairbanks7 planner/rebound diagnostic, not promotion evidence."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root, weighted_losses
from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds
from Co_Kaggle.g8.rl.p20.checkpoint import load_policy as load_p20
from Co_Kaggle.g8.rl.p23.checkpoint import load_policy as load_p23
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy

CASE = "building_train_7/fairbanks_7"
SEED = 184271
PLAN = (289, 408)
STEPS = 720
PHASES = {"all": (1, STEPS), "before": (1, PLAN[0]-1), "intervention": PLAN,
          "follow_through": (PLAN[1]+1, STEPS), "rebound_first_3h": (PLAN[1]+1, 444),
          "next_occupied_first_3h": (577, 612)}
TERMINAL = (288, 408, 444, 576, 612, 720)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def peak_temp(zones, day):
    if not zones or day is None:
        raise ValueError("Missing simulator zones or reference day band")
    temperatures = [float(z.zone_air_temperature) for z in zones]
    lo, hi = day
    return {"minimum_k": min(temperatures), "maximum_k": max(temperatures),
            "mean_k": math.fsum(temperatures)/len(temperatures),
            "mean_shortfall_to_day_floor_k": math.fsum(max(lo-t, 0) for t in temperatures)/len(temperatures),
            "mean_excess_above_day_ceiling_k": math.fsum(max(t-hi, 0) for t in temperatures)/len(temperatures)}

class Traced:
    def __init__(self, actor, apply_key):
        self.actor = actor
        self.apply_key = apply_key
        self.tick = 0
        self.day = None
        self.intervened = []
    def apply_count(self):
        return getattr(self.actor, "planner_counts", {}).get(self.apply_key, 0)
    def apply(self, baseline, obs, nominal):
        self.tick += 1
        self.day = baseline.comfort
        before = self.apply_count()
        action = self.actor.apply(baseline, obs, nominal)
        if self.apply_count() > before:
            self.intervened.append(self.tick)
            if not PLAN[0] <= self.tick <= PLAN[1]:
                raise ValueError(f"Planner applied outside preregistered interval at {self.tick}")
        return action

class Phase:
    def __init__(self):
        self.meter = SimulatorEnergy()
        self.losses = Counter()
        self.counts = Counter()
        self.peak = 0.0
    def observe(self, info, weighted, counts, peak):
        self.meter.update(info)
        self.losses.update(weighted)
        self.counts.update(counts)
        self.peak = max(self.peak, peak)
    def report(self):
        n = self.counts["steps"]
        return {"steps": n, "weighted_loss_components": {k: v/n for k,v in self.losses.items()},
                "score_sum": math.fsum(self.losses.values()), "simulator_energy_kwh": self.meter.report(),
                "occupied_constraints": {**{k:v for k,v in self.counts.items() if k != "steps"},
                                         "max_occupied_comfort_gap_k": self.peak}}

class Evaluator:
    def __init__(self, traced):
        self.traced = traced
        self.phases = {name:Phase() for name in PHASES}
        self.boundaries = {}
    def observe(self, info, response):
        tick = self.traced.tick
        weights = {"productivity_weight": response.productivity_weight,
                   "energy_cost_weight": response.energy_cost_weight,
                   "carbon_emission_weight": response.carbon_emission_weight}
        parts = weighted_losses(response.normalized_productivity_regret, response.normalized_energy_cost,
                                response.normalized_carbon_emission, weights)
        zones = list(info.zone_reward_infos.values())
        counts = Counter(dict(steps=1, occupied_zone_steps=0, occupied_no_airflow_steps=0,
                              occupied_zone_steps_gt_1k=0, occupied_zone_steps_gt_3k=0,
                              occupied_zone_steps_gt_5k=0))
        peak = 0.0
        for z in zones:
            if z.average_occupancy <= 0.0:
                continue
            t = z.zone_air_temperature
            gap = max(0.0, z.heating_setpoint_temperature-t, t-z.cooling_setpoint_temperature)
            peak = max(peak, gap)
            counts["occupied_zone_steps"] += 1
            counts["occupied_no_airflow_steps"] += int(z.air_flow_rate <= 1e-8)
            for d in (1, 3, 5):
                counts[f"occupied_zone_steps_gt_{d}k"] += int(gap > d)
        for k, (first, last) in PHASES.items():
            if first <= tick <= last:
                self.phases[k].observe(info, parts, counts, peak)
        if tick in TERMINAL:
            self.boundaries[str(tick)] = peak_temp(zones, self.traced.day)
    def report(self, row):
        output = {k:v.report() for k,v in self.phases.items()}
        for k, (first, last) in PHASES.items():
            if output[k]["steps"] != last - first + 1:
                raise ValueError(f"Incomplete {k} window")
        for key, actual in row["loss_components"].items():
            if not math.isclose(output["all"]["weighted_loss_components"][key], actual, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(f"Diagnostic loss mismatch {key}")
        return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("p20","p23","plan"), required=True)
    parser.add_argument("--apply-key", default="applied")
    args = parser.parse_args()
    root = default_data_root()
    item = next(c for c in manifest() if c["scenario"]==CASE and c["source"]=="shipped")
    cfg = root/"smart_buildings/training_scenarios"/CASE/"config.gin"
    src = None
    if args.arm == "p20":
        actor = load_p20()
    elif args.arm == "p23":
        actor = load_p23()
    else:
        sys.path.insert(0, str(Path(__file__).with_name("candidate_snapshot")))
        import heating_plan
        src = sha(Path(heating_plan.__file__))
        actor = heating_plan.HeatingPlanner(load_p10().parent, enabled=True, active_step_range=PLAN)
    tr = Traced(actor, args.apply_key)
    ev = Evaluator(tr)
    print("START", args.arm, CASE, STEPS, PLAN, flush=True)
    with simulator_seeds(root, SEED) as seeds:
        row = rollout_residual((root,CASE,STEPS,item["seed"],tr), config_path=cfg, observe_reward=ev.observe)
    if row["terminated"] or row["truncated"]:
        raise ValueError("Unexpected episode status on prefix")
    if args.arm == "plan":
        if src != sha(Path(heating_plan.__file__)):
            raise ValueError("Planner source changed during evaluation")
        if (len(actor.applied_steps) != tr.apply_count()
                or set(actor.applied_steps) != set(tr.intervened)):
            raise ValueError("Planner intervention count/tick receipt does not match the live gateway wrapper")
    print(json.dumps({**row, "arm":args.arm, "simulator_seeds":seeds, "scenario_seed":item["seed"],
                      "config_sha256":sha(cfg), "planner_sha256":src,
                      "weights_note":"weighted normalized loss components are not kWh; raw meters are simulator modeled",
                      "plan_steps_inclusive":PLAN, "phase_ranges_inclusive":PHASES, "phases":ev.report(row),
                      "terminal_and_boundary":ev.boundaries,
                      "planner_counts":getattr(actor,"planner_counts",{}),
                      "planner_applied_steps":tr.intervened}, allow_nan=False, sort_keys=True))

if __name__ == "__main__":
    main()

