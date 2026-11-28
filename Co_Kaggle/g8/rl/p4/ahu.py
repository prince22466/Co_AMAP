"""Per-AHU residuals and flow-preserving static-pressure reset for the simulator."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class AdaptiveSAT:
    base: float = 2.0
    high: float = 5.0
    margin: float = 0.0
    mode: str = "demand"

    def __post_init__(self):
        if not (0 <= self.base <= self.high <= 6 and 0 <= self.margin <= 1):
            raise ValueError("Invalid SAT offset or internal target margin")
        if self.mode not in {"demand", "temperate", "warm", "constant"}:
            raise ValueError("Invalid SAT mode")

    def _plan(self, baseline, obs, command):
        if not self.margin:
            return command
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (now > 0.5 or soon > 0.5 or baseline._schedule_fallback(obs) == baseline.comfort):
            return command
        original_read = baseline._read_zone

        def read(raw, zone, defaults):
            state = original_read(raw, zone, defaults)
            if state is None or state["heating_error_k"] > 0:
                return state
            low, high = (baseline._value(raw, zone[key]) for key in ("low", "high"))
            if not (245 <= low < high <= 335 and high - low <= 35):
                low, high = defaults
            target = max(low + 0.6, high - self.margin)
            return {**state, "cooling_error_k": max(0.0, state["temperature_k"] - target)}

        # Modify only the V23 planner's private target for this call. The
        # physical zone observations, schedule and reward are never changed.
        had_override = "_read_zone" in vars(baseline)
        baseline._read_zone = read
        try:
            return baseline.get_action(obs)
        finally:
            if had_override:
                baseline._read_zone = original_read
            else:
                del baseline._read_zone

    def apply(self, baseline, obs, command):
        command = self._plan(baseline, obs, command)
        continuous = command["continuous_action"].copy()
        discrete = command["discrete_action"]
        fallback = baseline._schedule_fallback(obs)
        for unit in baseline.ahus:
            index = unit["supply"]
            if index is None or not discrete[unit["run"]]:
                continue
            zones = [baseline._read_zone(obs, z, fallback) for z in unit["zones"]]
            if (not zones or any(z is None for z in zones)
                    or max(z["heating_error_k"] for z in zones) > 0.5):
                continue
            cool = max(z["cooling_error_k"] for z in zones)
            if self.mode == "demand":
                gain = min(1.0, cool / 2.0)
            elif self.mode == "temperate":
                outdoor = baseline._outdoor_temperature(obs, unit["outdoor"])
                weather = max(0.0, min(1.0, (300.0 - outdoor) / 10.0)) if math.isfinite(outdoor) else 0.0
                gain = weather * min(1.0, cool / 1.2)
            elif self.mode == "warm":
                gain = min(1.0, max(0.0, (cool - 0.3) / 1.7))
            else:
                gain = 0.0
            offset = self.base + (self.high - self.base) * gain
            continuous[index] = np.clip(float(continuous[index]) - offset / 10.0, -1.0, 1.0)
        return {"continuous_action": continuous, "discrete_action": discrete}


def reset_group(pressure, openings, *, headroom, strength, minimum):
    """Preserve each box's flow proxy d*sqrt(P), including the damper floor."""
    effective = np.maximum(openings, 0.1)
    target = max(minimum, pressure * (max(effective) / headroom) ** 2)
    if target >= pressure:
        return pressure, openings
    next_pressure = pressure + strength * (target - pressure)
    return next_pressure, np.minimum(headroom, effective * math.sqrt(pressure / next_pressure))


@dataclass(frozen=True)
class FlowReset:
    temperature: AdaptiveSAT
    strength: float = 1.0
    headroom: float = 0.98

    def __post_init__(self):
        if not (0 < self.strength <= 1 and 0.1 <= self.headroom <= 1):
            raise ValueError("Invalid pressure reset strength or damper headroom")

    def apply(self, baseline, obs, command):
        result = self.temperature.apply(baseline, obs, command)
        continuous, discrete = result["continuous_action"], result["discrete_action"]
        for unit in baseline.ahus:
            index = unit["pressure"]
            indices = [z["damper"] for z in unit["zones"]]
            if (index is None or not discrete[unit["run"]]
                    or not indices or any(j is None for j in indices)):
                continue
            positions = (continuous[indices].astype(np.float64) + 1.0) / 2.0
            pressure = (float(continuous[index]) + 1.0) * 1000.0
            next_pressure, openings = reset_group(pressure, positions, headroom=self.headroom,
                                                  strength=self.strength,
                                                  minimum=baseline.MIN_FAN_PRESSURE_PA)
            if next_pressure < pressure:
                continuous[index] = next_pressure / 1000.0 - 1.0
                continuous[indices] = 2.0 * openings - 1.0
        return result


SAT_POLICIES = (
    AdaptiveSAT(2, 5, 0, "temperate"), AdaptiveSAT(1, 6, 0, "warm"),
    AdaptiveSAT(2, 4, 0.45, "temperate"), AdaptiveSAT(2, 4, 0.85, "temperate"),
    AdaptiveSAT(2, 5, 0, "demand"),
)
FLOW_POLICIES = (
    FlowReset(AdaptiveSAT(2, 2, 0, "constant")),
    FlowReset(AdaptiveSAT(2, 5, 0, "temperate")),
    FlowReset(AdaptiveSAT(2, 4, 0.65, "temperate")),
)
