"""Adjust when to run and what heat was delivered, not air or water setpoints."""

import math

import numpy as np

from ..p10.model import PredictiveActor


class DutyActor(PredictiveActor):
    """Preserve P10 dispatch unless a stable AHU can defer a margin-only start."""

    def __init__(self, parent, *, coast=True, heat_feedback=True):
        self.coast = coast
        self.heat_feedback = heat_feedback
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.coast_ok = False
        self.previous_valves = None
        self.previous_tank = math.nan

    def initial_gain(self, baseline, zones):
        start = 0
        for unit in baseline.ahus:
            stop = start + len(unit["zones"])
            self.slices[id(unit)] = slice(start, stop)
            start = stop
        return super().initial_gain(baseline, zones)

    def targets(self, baseline, now, soon, people):
        bands = super().targets(baseline, now, soon, people)
        # Keep recovery, the first occupied hour, and unoccupied/fallback
        # operation identical. Only defer a command inside real comfort limits.
        self.coast_ok = bool(now and self.day_steps > 12)
        return bands

    def should_coast(self, unit, current, demand, lower, low):
        if not (self.coast and self.coast_ok and id(unit) in self.slices):
            return False
        sl = self.slices[id(unit)]
        idle = low - self.response.gain[sl] * lower
        real_low, real_high = self.baseline.comfort
        margin = 0.045
        return bool(
            np.all(current >= real_low + margin) and np.all(current <= real_high - margin)
            and np.all(idle >= real_low + margin) and np.all(idle <= real_high - margin)
            and np.max(np.abs(current - idle)) <= 0.08
            and np.max(np.abs(self.response.last_delta[sl])) <= 0.12
            and np.max(np.abs(demand)) <= 0.50
        )

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        if self.should_coast(unit, current, demand, lower, low):
            # Leave that AHU's commands at idle and send zero heat/air to the
            # predictor and shared pump aggregation. Other AHUs are untouched.
            zero = np.zeros_like(current)
            return zero, zero, zero
        return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

    @staticmethod
    def normalized_flow(continuous, valve_indices, pressure_index):
        """Effective valve fraction: opening multiplied by square-root pressure."""
        scale = np.sqrt(np.clip((float(continuous[pressure_index]) + 1.0) / 2.0, 0.0, 1.0))
        return scale * np.clip((np.asarray(continuous[valve_indices], dtype=float) + 1.0) / 2.0, 0.0, 1.0)

    def reconcile_pending_heat(self, baseline, measured):
        if not self.heat_feedback or self.baseline is not baseline or self.response is None:
            return
        valves = self.previous_valves
        self.previous_valves = None  # The actuator history is consumed once.
        if valves is None or not np.any(valves):
            return
        # On the lagged plant the preceding observation approximates the
        # water present at the coils during that action. A jump to the
        # setpoint on the current reading is consistent with an instant
        # plant; don't replace the nominal prediction in that case.
        if not (310.0 <= self.previous_tank < 349.5 and 310.0 <= measured < 349.5):
            return
        intercept, air = self.response.pending
        # The valve settings were sized for nominal 350 K. Cool water can
        # reduce delivered heat. Supply sensing is not synchronized to every
        # coil, so treat this as a bounded correction to the prediction,
        # not as a measured heat or meter reading.
        reduction = np.minimum(0.65, self.WATER * valves * (350.0 - self.previous_tank))
        self.response.pending = (intercept - reduction, air)

    def apply(self, baseline, obs, nominal):
        field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, field) if self.heat_feedback else math.nan
        self.reconcile_pending_heat(baseline, tank)
        result = super().apply(baseline, obs, nominal)
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and self.response is not None and result["discrete_action"][baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self.normalized_flow(result["continuous_action"], indices,
                                                        baseline.water_pressure)
        return result
