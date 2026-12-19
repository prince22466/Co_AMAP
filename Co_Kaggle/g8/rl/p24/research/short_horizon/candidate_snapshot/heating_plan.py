"""Experimental short-horizon binary AHU heat/coast planner, not a shipping policy."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor


@dataclass(frozen=True)
class Stage:
    run: bool
    airborne: np.ndarray
    valve: np.ndarray
    intercept: np.ndarray
    electr: float
    heat: float
    supply: float = 305.0
    peak: float = 1.0
    sat: float = 305.0
    recirc: float = 0.7
    damper: np.ndarray | None = None
    kind: str = "reference"


@dataclass(frozen=True)
class Node:
    x: np.ndarray
    free: np.ndarray
    gas: float
    electricity: float
    first: Stage | None
    ons: int
    rank: float = 0.0


def step_state(x, idle, gain, memory, a):
    """Same conductance and AR free-state recurrence used in P23 rollout."""
    x_next = (idle + gain * a.intercept) / (1.0 + gain * a.airborne)
    return x_next, idle + memory * (x_next - x)


def _cost(stage, price_electr, carbon_electr, price_gas, carbon_gas):
    return (stage.electricity * price_electr + stage.gas * price_gas,
            stage.electricity * carbon_electr + stage.gas * carbon_gas)


class HeatingPlanner(AdaptiveBuildingActor):
    """Choose one action from short hourly-scale joint heat/coast trajectories.

    Uses only P23 reconstructed gateway observations. The standard P23 command
    remains available; planning stops on cooling, invalid hardware, transition,
    or emergency. All plans are receding-horizon: no future command is locked.
    """

    HORIZON = 5
    BEAM = 5
    DRIFT_CORNERS = np.array([-0.025, 0.0, 0.025])[:, None]
    PULSE_DEPTHS = (0.0, 0.25, 0.55)
    PRICE_GAS = 7.50 / 293.07107
    CARBON_GAS = 53.12 / 293.07107
    MIN_IMPROVEMENT = 0.035

    def __init__(self, parent, *, enabled=True, active_step_range=None, **kwargs):
        self.planning_enabled = enabled
        self.active_step_range = active_step_range
        self.planner_counts = Counter()
        self.applied_steps = []
        super().__init__(parent, **kwargs)

    @staticmethod
    def _off(example, kind="off"):
        zeros = np.zeros_like(example)
        return Stage(False, zeros, zeros, zeros, 0.0, 0.0, kind=kind)

    def _stage_from_arrays(self, sat, recirc, peak, air, valve, supply, *, kind, damper=None):
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)
        reheat = np.minimum(valve * self.WATER * max(0.0, 350.0 - supply),
                            air * max(0.0, self.DISCHARGE - supply))
        fan = float(air.sum()) * fan_coeff * peak**2 * (2.0 - recirc)
        pump = pump_coeff * float(valve.max())**2 * float(valve.sum())
        return Stage(True, air, valve, air*supply+reheat, fan+pump, float(reheat.sum()),
                     supply, peak, sat, recirc, damper, kind)

    def _fallback_continuation(self, x, f, gain, low, high, area, outside, plant):
        # P23's noninitial rollout uses the P10-style minimum band heat
        # response (rounded demand threshold + legal minimum VAV opening).
        below = (low - f) / gain
        above = (high - f) / gain
        demand = np.clip(np.zeros_like(f), below, above)
        if np.max(np.abs(demand)) < 0.06 or np.all((f >= low) & (f <= high)):
            return self._off(x, kind="reference")
        r = plant.max_recirc
        supply = min(305., r*float(area @ x) + (1.-r)*outside)
        heat_air = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, low))
        flow = np.minimum(plant.max_peak, heat_air / self.AIR)
        peak = max(plant.min_peak, float(flow.max()))
        damper = np.maximum(plant.min_damper, flow/peak)
        air = self.AIR * peak * damper
        # Candidate never relies on saturation clipping. The reference
        # forecast does use the known base coil/air upper limits.
        if float(air.sum()) > plant.max_airflow:
            air *= plant.max_airflow / float(air.sum())
        q = np.clip(below - air*(supply - low), 0.0, air*max(0., self.DISCHARGE-supply))
        valves = np.minimum(1.0, q/(self.WATER*max(1.0, 350.-supply)))
        return self._stage_from_arrays(305.0, r, peak, air, valves, supply,
                                       kind="reference", damper=damper)

    def _allocated_stage(self, x, idle, g, low, high, area, outside, plant, depth):
        from room_allocate import allocate_stage

        # Moderate extra heat only where idle would soon call for heating. A
        # room already above its required target is not forced into the pulse.
        extra = depth * np.clip((low + 0.20 - idle) / 0.30, 0.0, 1.0)
        lower = np.minimum(high, low + extra)
        target = allocate_stage(
            x, idle, g, lower, high, outside, float(area @ x), self.ctx_tank,
            plant=plant, recirc_candidates=(plant.max_recirc,), sat_candidates=(305.0,),
        )
        if target is None:
            return None
        return Stage(True, target.airflow, target.valve, target.intercept,
                     float(target.fan_kw+target.pump_kw+target.chiller_kw),
                     float(target.boiler_kw), target.supply, target.peak, target.sat,
                     target.recirc, target.damper, "hold" if depth == 0 else f"pulse_{depth:.2f}")

    def _plan(self, current, free, gain, mem, low, high, area, outside, initial, plant):
        # Illustrative drift corners for control-model robustness; this is not
        # a probabilistic thermal/comfort guarantee in the actual simulator.
        init_x = np.broadcast_to(current, (3, len(current))).copy()
        init_free = free[None, :] + self.DRIFT_CORNERS
        ref = Node(init_x, init_free, 0.0, 0.0, None, 0)
        trajectory = []
        for ha in range(self.HORIZON):
            stage = initial if ha == 0 else self._fallback_continuation(
                ref.x[1], ref.free[1], gain, low, high, area, outside, plant)
            x, f = step_state(ref.x, ref.free, gain, mem, stage)
            ref = Node(x, f, ref.gas+stage.heat, ref.electricity+stage.electr,
                       initial, ref.ons + int(stage.run))
            trajectory.append(ref)

        step_hour = (int(self.ctx_hod) % 24 if math.isfinite(self.ctx_hod) else 12)
        ce = self.GRID_CARBON[step_hour] / 1000.0
        pe = (self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE)[step_hour] / 100.0
        # Static local price/carb within ≤25 minutes; final replay integrates
        # the evaluator's actual time-varying reward. Two separate cost gates.
        ref_e, ref_c = _cost(ref, pe, ce, self.PRICE_GAS, self.CARBON_GAS)
        if ref_e <= 1e-8 or ref_c <= 1e-8:
            return None

        # Candidate path must never be below the local comfort floor OR the
        # reference's predicted dip, whichever is less strict, by more than
        # a tiny model guard. A 15% claim needs real rollouts.
        base_low = low - 0.015
        base_high = high + 0.015
        beam = [Node(init_x, init_free, 0.0, 0.0, None, 0)]
        best = None
        for ha, target in enumerate(trajectory):
            lower = np.minimum(base_low[None, :], target.x - 0.012)
            upper = np.maximum(base_high[None, :], target.x + 0.012)
            active_low = np.minimum(low, target.x[1]+0.01)
            active_high = np.maximum(high, target.x[1]-0.01)
            options = []
            for node in beam:
                affordable = []
                if ha == 0:
                    affordable.append(initial)
                off = self._off(current)
                if np.all((node.free >= lower) & (node.free <= upper)):
                    affordable.append(off)
                for depth in self.PULSE_DEPTHS:
                    action = self._allocated_stage(
                        node.x[1], node.free[1], gain, active_low,
                        active_high, area, outside, plant, depth,
                    )
                    if action is not None:
                        affordable.append(action)
                for action in affordable:
                    x, f = step_state(node.x, node.free, gain, mem, action)
                    if np.any((x < lower) | (x > upper)):
                        self.planner_counts["comfort_node_reject"] += 1
                        continue
                    gas = node.gas + action.heat
                    electr = node.electricity + action.electr
                    if ha + 1 == self.HORIZON:
                        # Both terminal room T and the free next T proxy are
                        # near their fallbacks, not borrowed against future.
                        if (np.any(x < ref.x-0.045) or np.any(f < ref.free-0.045)
                                or np.any(x > ref.x+0.65)):
                            self.planner_counts["terminal_node_reject"] += 1
                            continue
                        # Charge one full predicted reheat recovery for whichever
                        # proxy is behind, even inside terminal tolerance.
                        debt_k = np.maximum(ref.x-x, ref.free-f)
                        rebound_gas = float(np.sum(np.maximum(0.0, debt_k) / gain, axis=1).max())
                    else:
                        rebound_gas = 0.35*float(np.sum(np.maximum(0.0, target.free[1]-f[1]) / gain))
                    first = node.first if node.first is not None else action
                    n = Node(x, f, gas+rebound_gas, electr, first, node.ons + int(action.run))
                    ec, carb = _cost(n, pe, ce, self.PRICE_GAS, self.CARBON_GAS)
                    rank = 0.5*(ec/ref_e + carb/ref_c)
                    options.append(Node(x, f, gas, electr, first, n.ons, rank))
                    if (ha + 1 == self.HORIZON and first.kind != "reference"
                            and n.ons < ref.ons and ec <= ref_e*(1.0-self.MIN_IMPROVEMENT)
                            and carb <= ref_c*(1.0-self.MIN_IMPROVEMENT)
                            and (best is None or rank < best[0])):
                        best = (rank, first, n.ons, ref.ons, ec/ref_e, carb/ref_c)
            if not options:
                self.planner_counts["no_feasible_beam"] += 1
                break
            # Keep at least one branch per first actuation before filling to the
            # beam limit; otherwise a locally cheap coast can crowd out pulses.
            options.sort(key=lambda n: n.rank)
            beam = []
            kinds = set()
            remainder = []
            for opt in options:
                if opt.first.kind not in kinds and len(beam) < self.BEAM:
                    beam.append(opt)
                    kinds.add(opt.first.kind)
                else:
                    remainder.append(opt)
            beam.extend(remainder[:self.BEAM-len(beam)])

        return best

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        prior_emergencies = self.decisions.get("emergency_tail_safe", 0)
        inherited = super().dispatch(unit, outside, current, demand, lower, low, high,
                                    continuous, discrete, flush_only=flush_only)
        if not self.planning_enabled or self.response is None:
            return inherited
        tick = self.response.steps
        if self.active_step_range is not None and not self.active_step_range[0] <= tick <= self.active_step_range[1]:
            return inherited
        sl = self.slices.get(id(unit))
        lo, hi = self.baseline.comfort
        air, inter, valves = inherited
        if (sl is None or self.hvac_id is None or self.hvac_id.is_ashp or flush_only
                or not (self.ctx_now and self.ctx_soon) or self.ctx_empty or self.ctx_eod_off
                or self.day_steps < 6 or self.end_steps > 0
                or self.decisions.get("emergency_tail_safe", 0) > prior_emergencies
                or not (349.5 <= self.ctx_tank <= 350.0) or not (248.0 <= outside <= lo-3.0)
                or np.any(current < lo-0.40) or np.any(current > hi-0.30)
                or np.any(demand < -0.07) or not np.any(valves > 0.0)):
            return inherited
        self.planner_counts["screened"] += 1
        from room_allocate import Plant

        area = self.areas[id(unit)]
        plant = Plant(
            air_per_peak=self.AIR, water_per_valve=self.WATER, min_peak=self.hvac_id.min_peak,
            max_peak=1.60, min_damper=self.hvac_id.min_damper,
            max_airflow=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx)*self.AIR_RHO_CP,
            max_recirc=min(0.7, self.hvac_id.max_recirc), discharge_k=self.DISCHARGE,
        )
        gain, mem = self.response.gain[sl], self.response.memory[sl]
        free = low - gain * lower
        sat = 295 + 10 * float(continuous[unit["supply"]])
        rec = (float(continuous[unit["recirc"]]) + 1.0) / 2.0
        peak = math.sqrt(max(0.0, (float(continuous[unit["pressure"]]) + 1.0)/0.20))
        mix = rec * float(area @ current) + (1.0 - rec) * outside
        if mix > sat + 1e-4 or peak > plant.max_peak + 1e-5:
            return inherited
        initial = self._stage_from_arrays(sat, rec, peak, air, valves, min(sat, mix), kind="reference")
        best = self._plan(current, free, gain, mem, low, high, area, outside, initial, plant)
        if best is None:
            self.planner_counts["no_improving_plan"] += 1
            return inherited
        _, action, count, ref_count, expense, carbon = best
        if action.kind == "reference":
            return inherited
        self.applied_steps.append(tick)
        self.planner_counts["applied"] += 1
        self.planner_counts[f"applied_{action.kind}"] += 1
        self.planner_counts["planned_ahu_on_steps_saved"] += ref_count-count
        self.planner_counts["planned_expense_fraction_sum"] += 1.0-expense
        self.planner_counts["planned_carbon_fraction_sum"] += 1.0-carbon
        discrete[unit["run"]] = int(action.run)
        if not action.run:
            continuous[unit["pressure"]] = -1.0
            for z in unit["zones"]:
                continuous[z["damper"]] = -1.0
            return action.airborne, action.intercept, action.valve
        continuous[unit["pressure"]] = float(np.clip(0.2*action.peak**2-1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((action.sat-295.0)/10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0*action.recirc-1.0, -1.0, 1.0))
        for z, dm in zip(unit["zones"], action.damper, strict=True):
            continuous[z["damper"]] = float(np.clip(2.0*dm-1.0, -1.0, 1.0))
        return action.airborne, action.intercept, action.valve
