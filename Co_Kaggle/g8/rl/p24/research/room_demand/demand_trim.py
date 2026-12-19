"""Development-only two-step causal pure cooling demand trim."""
import argparse
from collections import Counter
import json
import math
import sys
from unittest.mock import patch
import numpy as np

from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root, weighted_losses
from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds
from Co_Kaggle.g8.rl.p20.checkpoint import load_policy as load_p20
from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy


def trim_flow(air, floor, supply, current, idle, measured, delta, gain, memory, sigma, lo, hi):
    """Fixed plant pressures and SAT: independently trim only surplus room flows.

    Both a lag-corrected observed state and recent measured trend must show
    headroom. Compare two steps against the original airflow under the same
    disturbances. Choose largest of the admissible trims per room; no room
    depends on a vacancy label. 15-minute exposure is not presumed safe.
    """
    surplus = np.maximum(0.0, air - floor)
    warm_uncertainty = np.clip(0.12 * sigma + 0.012, 0.015, 0.080)
    forecast = idle + warm_uncertainty
    step = gain * supply
    t0 = (forecast + air * step) / (1.0 + gain * air)
    w0 = (forecast + warm_uncertainty + memory * (t0 - current) + step * air) / (1.0 + gain * air)
    room_has_headroom = (
        (surplus > 0.003) & (supply < current - 1.0) &
        (measured <= hi - 0.12) & (current <= hi - 0.10) &
        (current >= lo - 0.02) & (delta <= 0.20) &
        (t0 <= hi - 0.025) & (w0 <= hi - 0.025)
    )
    fractions = np.asarray((0.20, 0.40, 0.65, 0.90))[:, None]
    options = air[None, :] - fractions * surplus[None, :]
    temps = (forecast + options * step) / (1.0 + gain * options)
    temps2 = (forecast + warm_uncertainty + memory * (temps - current) +
              options * step) / (1.0 + gain * options)
    succeeds = (room_has_headroom[None, :] &
                (temps <= hi - 0.035) & (temps2 <= hi - 0.035) &
                (temps - t0 <= 0.12) & (temps2 - w0 <= 0.14))
    reductions = np.max(np.where(succeeds, fractions * surplus, 0.0), axis=0)
    return air - reductions, room_has_headroom, surplus


class Trim(AdaptiveBuildingActor):
    def __init__(self, parent, enabled, stop):
        self.enabled = enabled
        self.stop = stop
        self.tick = 0
        self.counter = Counter()
        super().__init__(parent)

    def apply(self, baseline, obs, nominal):
        self.tick += 1
        return super().apply(baseline, obs, nominal)

    def dispatch(self, unit, outside, current, demand, lower, low, high,
                 continuous, discrete, *, flush_only=False):
        result = super().dispatch(unit, outside, current, demand, lower, low, high,
                                  continuous, discrete, flush_only=flush_only)
        air, intercept, valves = result
        sl = self.slices.get(id(unit))
        if self.tick > self.stop:
            self.counter["rebound_no_trims"] += 1
            return result
        if sl is None or flush_only or not self.ctx_now or not self.ctx_soon or self.ctx_empty or self.ctx_eod_off:
            self.counter["context_skip"] += 1
            return result
        if discrete[unit["run"]] != 1 or np.any(air <= 0) or np.any(valves > 1e-8):
            self.counter["mixed_load_or_idle"] += 1
            return result
        if outside <= float(np.mean(current)) + 1.0:
            self.counter["not_hot"] += 1
            return result
        lim = self._running_limits()
        min_damper = lim.min_damper if lim else 0.10
        peak = math.sqrt(max(0.0, (float(continuous[unit["pressure"]]) + 1.0) / 0.20))
        dampers = np.array([(float(continuous[z["damper"]]) + 1.0) / 2.0 for z in unit["zones"]])
        nominal_command = self.AIR * peak * dampers
        if not np.allclose(nominal_command, air, atol=1e-5, rtol=1e-5):
            self.counter["clipped_or_mismatched_flow"] += 1
            return result
        lo, hi = self.baseline.comfort
        gain = self.response.gain[sl]
        supply = intercept / air
        new, eligible, surplus = trim_flow(
            air, self.AIR * peak * min_damper, supply, current, low - gain * lower,
            self.response.last[sl], self.response.last_delta[sl], gain,
            self.response.memory[sl], self.response.sigma[sl], lo, hi,
        )
        self.counter["screen_ahu_steps"] += 1
        self.counter["screen_room_steps"] += len(air)
        self.counter["headroom_room_steps"] += int(eligible.sum())
        self.counter["surplus_kWK_hours_screened"] += float(surplus.sum()) / 12
        self.counter["supply_air_kWK_hours_screened"] += float(air.sum()) / 12
        removed = air - new
        selected = removed > 1e-7
        reduction = float(np.sum(removed))
        if reduction <= 0.006:
            self.counter["no_safe_material_trim"] += 1
            return result
        self.counter["passes_airflow_screen"] += 1
        self.counter["predicted_trim_kWK_hours"] += reduction / 12
        self.counter["trim_room_steps"] += int(selected.sum())
        if not self.enabled:
            return result
        self.counter["applied"] += 1
        for i in np.flatnonzero(selected):
            zone = unit["zones"][i]
            continuous[zone["damper"]] = float(np.clip(2 * new[i] / (self.AIR * peak) - 1, -1, 1))
        return new, new * supply, np.zeros_like(air)


class Metrics:
    def __init__(self, stop, steps):
        self.stop = stop
        self.steps = steps
        self.tick = 0
        self.active = False
        self.rates = {}
        self.phases = {
            k: {"meter": SimulatorEnergy(), "loss": Counter(), "vav": Counter(),
                "ticks": 0, "max_occupied_deviation_K": 0.0}
            for k in ("intervention", "rebound")
        }
        self.snap = {}

    def solve_hook(self, solve):
        def wrapper(building, *a, **k):
            self.rates = {}
            self.active = True
            try:
                return solve(building, *a, **k)
            finally:
                self.active = False
        return wrapper

    def coil_hook(self, reheat):
        def wrapper(vav, *a, **k):
            watts = reheat(vav, *a, **k)
            if self.active:
                key = vav.device_id()
                if key in self.rates:
                    raise ValueError(f"VAV coil counted twice in physical solve: {key}")
                self.rates[key] = (max(0.0, watts), max(0.0, vav.flow_rate_demand))
            return watts
        return wrapper

    def observe(self, info, response):
        self.tick += 1
        p = self.phases["intervention" if self.tick <= self.stop else "rebound"]
        p["ticks"] += 1
        p["meter"].update(info)
        p["loss"].update(weighted_losses(
            response.normalized_productivity_regret, response.normalized_energy_cost,
            response.normalized_carbon_emission,
            {"productivity_weight": response.productivity_weight, "energy_cost_weight": response.energy_cost_weight,
             "carbon_emission_weight": response.carbon_emission_weight},
        ))
        if not self.rates:
            raise ValueError("Measured solve emitted no VAV coil records")
        # Evaluation only; no policy reads any of this sensor/solver data.
        p["vav"].update(coil_kwh=math.fsum(w for w, _ in self.rates.values()) / 12000.0,
                        air_m3=math.fsum(v for _, v in self.rates.values()) * 300.0)
        zones = list(info.zone_reward_infos.values())
        p["max_occupied_deviation_K"] = max(p["max_occupied_deviation_K"], max(
            (max(0.0, v.heating_setpoint_temperature - v.zone_air_temperature,
                 v.zone_air_temperature - v.cooling_setpoint_temperature)
             for v in zones if v.average_occupancy > 0), default=0.0))
        if self.tick in (self.stop, self.stop + 12, self.steps):
            values = [v.zone_air_temperature for v in zones]
            self.snap[str(self.tick)] = {"min_K": min(values), "max_K": max(values),
                                         "mean_K": float(np.mean(values))}

    def report(self):
        return {name: {**v, "meter": v["meter"].report()} for name, v in self.phases.items()}


def run(args):
    root = default_data_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from smart_buildings.smart_control.simulator.simulator_flexible_floor_plan import SimulatorFlexibleGeometries
    from smart_buildings.smart_control.simulator.vav import Vav
    named = {"building_train_1/phoenix_5", "building_train_2/singapore_1"}
    if args.case not in named:
        raise ValueError("Development-only lane uses exactly Phoenix 5 or Singapore 1")
    row = next(c for c in manifest() if c["scenario"] == args.case and c["source"] == "shipped")
    path = root / "smart_buildings/training_scenarios" / args.case / "config.gin"
    actor = load_p20() if args.arm == "p20" else Trim(load_p10().parent, args.arm == "trim", args.stop)
    meter = Metrics(args.stop, args.steps)
    with (simulator_seeds(root, args.seed) as seeds,
          patch.object(SimulatorFlexibleGeometries, "execute_step_sim",
                       meter.solve_hook(SimulatorFlexibleGeometries.execute_step_sim)),
          patch.object(Vav, "compute_reheat_energy_rate", meter.coil_hook(Vav.compute_reheat_energy_rate))):
        result = rollout_residual((root, args.case, args.steps, row["seed"], actor),
                                  config_path=path, observe_reward=meter.observe)
    phases = meter.report()
    for k in ("comfort", "energy", "carbon"):
        if not math.isclose(sum(v["loss"][k] for v in phases.values()) / args.steps,
                            result["loss_components"][k], rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"phase and full replay scores disagree for {k}")
    return dict(result, arm=args.arm, stop=args.stop, simulator_seeds=seeds,
                counters=getattr(actor, "counter", {}), phases=phases,
                evaluation_room_checkpoints=meter.snap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="building_train_1/phoenix_5")
    parser.add_argument("--steps", type=int, default=456)
    parser.add_argument("--stop", type=int, default=408)
    parser.add_argument("--seed", type=int, default=184271)
    parser.add_argument("--arm", choices=("p20", "p23", "trim"), required=True)
    args = parser.parse_args()
    print("START", args, flush=True)
    print(json.dumps(run(args), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
