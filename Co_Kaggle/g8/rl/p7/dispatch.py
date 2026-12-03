"""Use measured outdoor temperature to choose the heating and cooling controllers."""

import math
from dataclasses import dataclass

from .model import ZoneActor


@dataclass(frozen=True)
class WeatherActor:
    parent: object
    cold: ZoneActor
    cold_below: float
    warm_above: float
    warm_gain: float

    def __post_init__(self):
        if not (240 <= self.cold_below < self.warm_above <= 320 and 0 < self.warm_gain <= 1):
            raise ValueError("Invalid weather policy coefficients")

    def apply(self, baseline, obs, nominal):
        # The public gateway can expose this field directly in Kelvin even
        # when normalization statistics are present in the scenario metadata.
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit["outdoor"])
            outside = (
                raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit["outdoor"])
            )
            if math.isfinite(outside):
                break
        else:
            return self.parent.apply(baseline, obs, nominal)
        if outside < self.cold_below:
            return self.cold.apply(baseline, obs, nominal)
        result = self.parent.apply(baseline, obs, nominal)
        if outside < self.warm_above:
            return result
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return result
        if max(now, soon) < 0.5:
            idle, off = baseline._make_idle_actions()
            return {"continuous_action": idle, "discrete_action": off}
        continuous = result["continuous_action"].copy()
        discrete = result["discrete_action"].copy()
        low, high = baseline.comfort
        target = high - min(1.25, (high - low) / 2)
        fallback = baseline._schedule_fallback(obs)
        for unit in baseline.ahus:
            zones = unit["zones"]
            if (
                not zones
                or unit["pressure"] is None
                or unit["supply"] is None
                or any(z["damper"] is None for z in zones)
            ):
                continue
            states = [baseline._read_zone(obs, z, fallback) for z in zones]
            if any(s is None or s["heating_error_k"] > 0 for s in states):
                continue
            loads = [max(0.0, s["temperature_k"] - target) for s in states]
            if max(loads) <= 0:
                continue
            discrete[unit["run"]] = 1
            continuous[unit["pressure"]] = -0.8
            continuous[unit["supply"]] = -1.0
            for zone, load in zip(zones, loads):
                continuous[zone["damper"]] = 2 * min(1.0, self.warm_gain * load) - 1.0
                if zone["valve"] is not None:
                    continuous[zone["valve"]] = -1.0
        return {"continuous_action": continuous, "discrete_action": discrete}
