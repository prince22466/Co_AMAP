"""Warm cooling-timing development probe, not a held-out result or a policy PR."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import numpy as np

from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root, weighted_losses
from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds
from Co_Kaggle.g8.rl.p20.checkpoint import load_policy as load_p20
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor


# A plan is (number of precooling steps, number of coast steps, target depth K).
MACROS = ((0, 0, 0.0), (0, 1, 0.0), (0, 2, 0.0), (1, 1, 0.35),
          (1, 2, 0.55), (1, 3, 0.85), (2, 2, 0.45), (2, 3, 0.65))
HORIZON = 10
DEFAULT_CUTOFF = 408


def predict_schedule(x, free, gain, memory, sigma, area, outdoor, low, high,
                     baseline_air, baseline_intercept, baseline_peak, baseline_sat, baseline_rec,
                     *, air_per_peak, air_rho_cp, min_peak, min_damper, max_flow,
                     rec, sat, cop, fan_eff, loss_per_kw, diag=None, backward=False):
    """Compare fixed macros with same saturated device model and greedy rebound.

    Each candidate has cool/warm disturbance envelopes; the required flow is
    selected against the warm forecast and then propagated on both. The
    projection tracks legal minima; it rejects rather than pretending to meet
    targets which violate the common airflow cap. Baseline h=0 is the actual
    inherited P23 action. The no-mod branch after h=0 is a modeled greedy
    continuation, not a replay of P23's future actions.
    """
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(free)):
        return None, "nonfinite"
    n = len(MACROS)
    z = len(x)
    xs = np.broadcast_to(x, (n, 2, z)).copy()
    fs = np.broadcast_to(free, (n, 2, z)).copy()
    uncertainty = np.clip(np.asarray(sigma) * 0.075, 0.01, 0.055)
    signed_disturbance = np.stack((-uncertainty, uncertainty))
    k_elec = np.zeros((n, 2))
    weighted = np.zeros((n, 2, 2))
    worst_dev = np.zeros((n, 2))
    feasible = np.ones(n, dtype=bool)
    pressure_ok, total_flow_ok, cold_ok, hot_ok = (np.ones(n, dtype=bool) for _ in range(4))
    run_count = np.zeros(n, dtype=int)
    mode = np.array(MACROS)
    targets = np.full((n, 1), high - 0.10)
    incoming_flow = np.maximum(0.0, free - x)
    first = []
    floor = low + 0.045
    soft_ceiling = high - 0.025
    max_air = max_flow * air_rho_cp

    for h in range(HORIZON):
        f = fs + signed_disturbance[None, :, :]
        goal = np.broadcast_to(targets, (n, z)).copy()
        pre = h < mode[:, 0]
        # Never blindly cool a room that is already colder than its neighbors.
        # Budget limited headroom only where its drift or temperature uses it.
        deep = np.minimum(mode[:, 2, None],
                          0.22 + mode[:, 1, None] * incoming_flow[None, :])
        goal[pre] = np.maximum(low + 0.40, goal[pre] - deep[pre])
        if backward:
            # At the last on-step before a committed coast, solve the active
            # temperature target backwards from every coast step. If x1 is
            # the controlled room temperature and a = free + e - m*x, then
            # the kth coast is (1 + m + ... + m**(k-1))*a + m**k * x1.
            # No lower comfort/actuator limit is relaxed to make it feasible.
            for row in np.flatnonzero(pre & (h + 1 == mode[:, 0])):
                a = f[row] - memory * xs[row]
                safe_target = np.full(z, high - 0.10)
                factor = np.ones(z)
                for k in range(1, int(mode[row, 1]) + 1):
                    safe_target = np.minimum(safe_target, np.min(
                        (soft_ceiling - 0.035 - factor * a) / (memory ** k), axis=0))
                    factor += memory ** k
                if diag is not None and np.any(safe_target <= low + 0.045):
                    diag["backward_unreachable_without_cold"] += 1
                goal[row] = np.maximum(low + 0.045, safe_target)
        forced_coast = (h >= mode[:, 0]) & (h < mode[:, 0] + mode[:, 1])
        ret = np.einsum("ntz,z->nt", xs, area)
        mixed = rec * ret + (1.0 - rec) * outdoor
        supply = np.minimum(sat, mixed)
        warm_supply = np.max(supply, axis=1)
        hottest_free = np.max(f, axis=1)
        required = np.maximum(0.0, hottest_free - goal) / (
            gain[None, :] * np.maximum(0.8, goal - warm_supply[:, None])
        )
        running = (~forced_coast) & (np.any(hottest_free > goal, axis=1) | pre)
        desired_peak = np.maximum(min_peak, np.max(required, axis=1) / air_per_peak)
        # Manufacture no benefit by treating a nominal pressure outside the
        # normalized competition range as legal.
        pressure_ok &= (~running) | (desired_peak <= math.sqrt(10.0))
        peaks = np.clip(desired_peak, min_peak, math.sqrt(10.0))
        dampers = np.clip(required / (air_per_peak * peaks[:, None]), min_damper, 1.0)
        air = np.where(running[:, None], air_per_peak * peaks[:, None] * dampers, 0.0)
        total_flow_ok &= air.sum(axis=1) <= max_air + 1e-8
        intercept = air[:, None, :] * supply[:, :, None]
        if h == 0:
            peaks[0] = baseline_peak
            air[0] = baseline_air
            intercept[0] = baseline_intercept
            mixed[0] = baseline_rec * ret[0] + (1.0 - baseline_rec) * outdoor
            supply[0] = np.minimum(baseline_sat, mixed[0])
            running[0] = bool(np.any(baseline_air > 0.0))
            pressure_ok[0] = True
            total_flow_ok[0] = True
            first = [(bool(running[i]), float(peaks[i]), dampers[i].copy(), air[i].copy(),
                      air[i] * float(np.minimum(sat, rec * float(area @ x) + (1.0 - rec) * outdoor)))
                     for i in range(n)]
        xnext = (f + gain * intercept) / (1.0 + gain * air[:, None, :])
        fs = fs + memory * (xnext - xs)
        xs = xnext
        # Count two independently scored components and static compressor kWh.
        recs = np.full(n, rec)
        if h == 0:
            recs[0] = baseline_rec
        kw = air.sum(axis=1)[:, None] * (
            200.0 * peaks[:, None] ** 2 * (2.0 - recs[:, None]) /
            (1000.0 * fan_eff * air_rho_cp) + np.maximum(0.0, mixed - supply) / cop
        )
        k_elec += kw / 12.0
        weighted += kw[:, :, None] * loss_per_kw[h]
        worst_dev = np.maximum(worst_dev, np.max(np.maximum(0.0, np.maximum(low - xs, xs - high)), axis=2))
        run_count += running
        # All candidate room temperatures stay in common occupied limits;
        # use no oracle vacancy signal and permit no tail increase by proposal.
        cold_ok[1:] &= np.all(xs[1:] >= floor, axis=(1, 2))
        hot_ok[1:] &= np.all(xs[1:] <= soft_ceiling, axis=(1, 2))
        if diag is not None and h == 0:
            diag["first_cold_reject"] += int(np.sum(~cold_ok[1:]))
            diag["first_hot_reject"] += int(np.sum(~hot_ok[1:]))
            diag["first_flow_reject"] += int(np.sum(~(pressure_ok[1:] & total_flow_ok[1:])))
            diag["first_all_checks_feasible"] += int(np.sum(cold_ok[1:] & hot_ok[1:] & pressure_ok[1:] & total_flow_ok[1:]))
            stable_until = cold_ok & hot_ok & pressure_ok & total_flow_ok
        elif diag is not None:
            now_stable = cold_ok & hot_ok & pressure_ok & total_flow_ok
            diag[f"first_failure_h{h+1}"] += int(np.sum((stable_until & ~now_stable)[1:]))
            stable_until = now_stable

    feasible = pressure_ok & total_flow_ok & cold_ok & hot_ok
    if diag is not None:
        diag["candidate_forecasts"] += n - 1
        diag["any_cold_reject"] += int(np.sum(~cold_ok[1:]))
        diag["any_hot_reject"] += int(np.sum(~hot_ok[1:]))
        diag["any_pressure_reject"] += int(np.sum(~pressure_ok[1:]))
        diag["any_total_flow_reject"] += int(np.sum(~total_flow_ok[1:]))
        diag["any_band_reject"] += int(np.sum(~(cold_ok[1:] & hot_ok[1:])))
        diag["any_flow_reject"] += int(np.sum(~(pressure_ok[1:] & total_flow_ok[1:])))
        diag["any_constraint_feasible"] += int(np.sum(feasible[1:]))

    # Do not exploit warmer terminal rooms or a warmer pending/free forecast.
    no_debt = np.all(xs <= xs[0] + 0.045, axis=(1, 2)) & np.all(fs <= fs[0] + 0.045, axis=(1, 2))
    cheaper = np.all(weighted < 0.99 * weighted[0] - 1e-10, axis=(1, 2))
    lower_kwh = np.all(k_elec < 0.99 * k_elec[0] - 1e-8, axis=1)
    safe = np.all(worst_dev <= worst_dev[0] + 1e-8, axis=1)
    better = feasible & no_debt & cheaper & lower_kwh & safe
    better[0] = False
    if not np.any(better):
        if not feasible[1:].any():
            return None, "band_or_flow"
        if not np.any(feasible[1:] & no_debt[1:]):
            return None, "terminal_debt"
        return None, "no_saving"
    cost = weighted.sum(axis=2).max(axis=1)
    i = int(np.argmin(np.where(better, cost, np.inf)))
    return (first[i], i, int(run_count[i]), int(run_count[0]), float((k_elec[0] - k_elec[i]).min())), "eligible"


class Timing(AdaptiveBuildingActor):
    def __init__(self, parent, enable, stop, backward=False):
        self.enable = enable
        self.backward = backward
        self.stop = stop
        self.tick = 0
        self.counter = Counter()
        self.snapshot = {}
        super().__init__(parent)

    def apply(self, baseline, obs, nominal):
        self.tick += 1
        # Snapshot is observable room-air only (not the simulator hidden state).
        # Used only in the receipt at the intervention/rebound boundary.
        if self.tick in (self.stop + 1, 433, 457):
            vals = []
            for u in baseline.ahus:
                for z in u["zones"]:
                    st = baseline._read_zone(obs, z, baseline.comfort)
                    if st is not None and math.isfinite(st["temperature_k"]):
                        vals.append(st["temperature_k"])
            if vals:
                self.snapshot[str(self.tick)] = {"min_K": min(vals), "max_K": max(vals),
                                                 "mean_K": float(np.mean(vals))}
        return super().apply(baseline, obs, nominal)

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        exact = super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete,
                                 flush_only=flush_only)
        air0, inter0, valves0 = exact
        lo, hi = self.baseline.comfort
        sl = self.slices.get(id(unit))
        if self.tick > self.stop:
            self.counter["rebound_unmodified"] += 1
            return exact
        if (sl is None or flush_only or not self.ctx_now or not self.ctx_soon
                or self.ctx_empty or self.ctx_eod_off or not math.isfinite(self.ctx_hod)):
            self.counter["schedule_skip"] += 1
            return exact
        if outside <= float(np.mean(current)) + 1.0 or np.any(valves0 > 1e-8) or np.any(demand > 0.08):
            self.counter["not_pure_cooling"] += 1
            return exact
        if np.any(current < lo + 0.025) or np.any(current > hi + 0.15):
            self.counter["comfort_guard"] += 1
            return exact
        if not np.any(air0 > 0.0):
            self.counter["parent_idle"] += 1
            return exact
        self.counter["searched"] += 1
        gain = self.response.gain[sl]
        free = low - gain * lower
        limits = self._running_limits()
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
        max_rec = min(0.70, limits.max_recirc) if limits else 0.70
        cap = (self.hvac_id.get_ahu_max_flow(self._ahu_index(unit))
               if self.hvac_id is not None else self.MAX_FLOW_M3_S)
        sat0 = 295 + 10 * float(continuous[unit["supply"]])
        rec0 = (float(continuous[unit["recirc"]]) + 1) / 2
        peak0 = math.sqrt(max(0.0, (float(continuous[unit["pressure"]]) + 1) / 0.20))
        hours = ((self.ctx_hod + np.arange(HORIZON) / 12.0) % 24.0).astype(int)
        prices = (self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE)[hours] / 100
        carbon = self.GRID_CARBON[hours] / 1000
        weights = 0.2 * np.column_stack((
            prices / (80.0 * prices + 205.0 * self.GAS_PRICE_USD_KWH),
            carbon / (80.0 * carbon + 205.0 * self.GAS_CARBON_KG_KWH),
        )) / self.num_ahus
        # Hold the same active supply setpoint in all timing candidates; only
        # run/coast scheduling and room air delivery may change.
        plan, reason = predict_schedule(
            current, free, gain, self.response.memory[sl], self.response.sigma[sl],
            self.areas[id(unit)], outside, lo, hi,
            air0, inter0, peak0, sat0, rec0,
            air_per_peak=self.AIR, air_rho_cp=self.AIR_RHO_CP, min_peak=min_peak,
            min_damper=min_damper, max_flow=cap, rec=max_rec, sat=sat0,
            cop=self.COOL_COP, fan_eff=self.FAN_EFF, loss_per_kw=weights, diag=self.counter,
            backward=self.backward,
        )
        self.counter[reason] += 1
        if plan is None:
            return exact
        (running, peak, damp, air, intercept), i, count, ref_count, saving = plan
        self.counter[f"macro_{i}"] += 1
        self.counter["projected_steps_saved"] += ref_count - count
        self.counter["projected_kwh_saved"] += saving
        if not self.enable:
            return exact
        self.counter["applied"] += 1
        self.counter["applied_coast" if not running else "applied_running"] += 1
        if running and np.allclose(air, air0, rtol=0.0, atol=1e-9) and abs(max_rec-rec0) < 1e-9:
            self.counter["no_actual_air_change"] += 1
        discrete[unit["run"]] = int(running)
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0)) if running else -1.0
        continuous[unit["recirc"]] = float(np.clip(2 * max_rec - 1.0, -1.0, 1.0))
        for zone, d in zip(unit["zones"], damp, strict=True):
            continuous[zone["damper"]] = float(np.clip(2 * d - 1.0, -1.0, 1.0)) if running else -1.0
        return air, intercept, np.zeros_like(air)


def run(args):
    root = default_data_root()
    profile = next(c for c in manifest() if c["scenario"] == args.case and c["source"] != "transfer")
    if len(args.case.split("/")) != 2 or args.case.split("/")[0] not in (
        "building_train_1", "building_train_2", "building_train_4", "building_train_7",
    ):
        raise ValueError("This tuning probe is restricted to development or donor buildings")
    config = root / "smart_buildings/training_scenarios" / args.case / "config.gin"
    actor = load_p20() if args.arm == "p20" else Timing(load_p10().parent, args.arm == "timing", args.stop,
                                                        backward=args.backward)
    phases = {phase: {"meter": SimulatorEnergy(), "loss": Counter(), "ticks": 0,
                      "fan_positive_report_steps": 0, "max_occupied_deviation_K": 0.0} for phase in ("intervention", "rebound")}
    tick = 0
    checkpoints = {}

    def observe(info, response):
        nonlocal tick
        tick += 1
        phase = "intervention" if tick <= args.stop else "rebound"
        p = phases[phase]
        p["ticks"] += 1
        p["meter"].update(info)
        temperatures = [v.zone_air_temperature for v in info.zone_reward_infos.values()]
        if temperatures and tick in (args.stop, args.stop + 12, args.steps):
            checkpoints[str(tick)] = dict(mean_K=float(np.mean(temperatures)),
                                          max_K=max(temperatures), min_K=min(temperatures))
        p["max_occupied_deviation_K"] = max(p["max_occupied_deviation_K"], max(
            (max(0.0, v.heating_setpoint_temperature - v.zone_air_temperature,
                 v.zone_air_temperature - v.cooling_setpoint_temperature)
             for v in info.zone_reward_infos.values() if v.average_occupancy > 0), default=0.0))
        p["fan_positive_report_steps"] += sum(
            val.blower_electrical_energy_rate > 1e-6 for val in info.air_handler_reward_infos.values()
        )
        p["loss"].update(weighted_losses(response.normalized_productivity_regret,
                                         response.normalized_energy_cost,
                                         response.normalized_carbon_emission,
                                         {"productivity_weight": 0.6, "energy_cost_weight": 0.2, "carbon_emission_weight": 0.2}))

    with simulator_seeds(root, args.seed) as seeds:
        r = rollout_residual((root, args.case, args.steps, profile["seed"], actor),
                             config_path=config, observe_reward=observe)
    for key in ("comfort", "energy", "carbon"):
        if not math.isclose(sum(v["loss"][key] for v in phases.values()) / args.steps,
                            r["loss_components"][key], rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"phase and full replay scores disagree for {key}")
    r.update(arm=args.arm, stop=args.stop, backward_pulse=args.backward,
             simulator_seeds=seeds, counters=getattr(actor, "counter", {}),
             evaluator_room_checkpoints=checkpoints,
             snapshots=getattr(actor, "snapshot", {}),
             phases={name: {**v, "meter": v["meter"].report()} for name, v in phases.items()})
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="building_train_1/phoenix_5")
    parser.add_argument("--steps", type=int, default=456)
    parser.add_argument("--stop", type=int, default=DEFAULT_CUTOFF)
    parser.add_argument("--seed", type=int, default=184271)
    parser.add_argument("--arm", choices=("p20", "p23", "timing"), required=True)
    parser.add_argument("--backward", action="store_true", help="derive last pre-cool target from the coast guard")
    args = parser.parse_args()
    if args.steps - args.stop < 12:
        parser.error("leave at least one hour for rebound")
    print("START", args, flush=True)
    print(json.dumps(run(args), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
