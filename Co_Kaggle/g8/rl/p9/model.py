"""Bounded schedule and equipment controls over the released P8 dispatcher."""

from collections import deque
from dataclasses import replace
import math


class HeatingTimingActor:
    """Use the coldest served zone to set a building-wide heating target."""

    def __init__(self, parent, weights):
        self.parent = parent
        self.weights = tuple(float(weight) for weight in weights)
        if len(self.weights) not in (8, 12, 16) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError("P9 requires eight timing weights and optional four-weight equipment controls")
        self.active = any(self.weights)
        self.learn_cooling = any(self.weights[12:])
        self.history = deque(maxlen=4)
        self.baseline = None

    def apply(self, baseline, obs, nominal):
        if not self.active:
            return self.parent.apply(baseline, obs, nominal)
        if baseline is not self.baseline:
            self.baseline = baseline
            self.history.clear()

        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            self.history.clear()
            return self.parent.apply(baseline, obs, nominal)

        if self.learn_cooling and self.parent.warm_enabled and max(now, soon) >= 0.5:
            cooling_reset = self.warm_supply_reset(baseline, obs)
            if cooling_reset > 0.0:
                self.history.clear()
                settings = replace(self.parent.settings, cooling_sat_reset=cooling_reset)
                return replace(self.parent, settings=settings).apply(baseline, obs, nominal)
        observation = self.cold_zones(baseline, obs) if self.parent.cold_enabled else None
        if observation is None:
            self.history.clear()
            return self.parent.apply(baseline, obs, nominal)
        temperatures, outdoor = observation
        self.history.append(temperatures)
        coldest = min(temperatures, key=temperatures.get)
        if now >= 0.5 or len(self.history) < 4 or coldest not in self.history[0]:
            return self.parent.apply(baseline, obs, nominal)

        low, high = baseline.comfort
        temperature = temperatures[coldest]
        cooling_trend = self.history[0][coldest] - temperature
        features = (1.0, self.bounded((275.0 - outdoor) / 20.0),
                    self.bounded((low - temperature) / 5.0), self.bounded(cooling_trend))
        settings = self.parent.settings
        if soon < 0.5:
            adjustment = sum(w * x for w, x in zip(self.weights[:4], features))
            settings = replace(settings, night_setback=min(5.0, max(2.0, settings.night_setback + adjustment)))
            if len(self.weights) >= 12 and low - settings.night_setback - temperature < 1.5:
                # Trim the water temperature during light eco heating. P8's
                # shared-plant coordination still handles every active AHU.
                adjustment = 6.0 * sum(w * x for w, x in zip(self.weights[8:12], features))
                water_floor = max(310.0, settings.water_min_k - min(15.0, max(0.0, adjustment)))
                settings = replace(settings, water_min_k=water_floor)
        else:
            adjustment = sum(w * x for w, x in zip(self.weights[4:8], features))
            margin = min(1.5, max(0.0, settings.margin + adjustment))
            effective_margin = min(max(margin, settings.margin), (high - low) / 2.0)
            # P8 shares this setting with cold-side cooling. In a mixed load,
            # preserve both its heating and cooling targets.
            if max(temperatures.values()) <= high - effective_margin:
                settings = replace(settings, margin=margin)
        if settings == self.parent.settings:
            return self.parent.apply(baseline, obs, nominal)
        return replace(self.parent, settings=settings).apply(baseline, obs, nominal)

    def cold_zones(self, baseline, obs):
        temperatures = {}
        outdoor = math.inf
        for index, unit in enumerate(baseline.ahus):
            outside = self.outdoor_temperature(baseline, obs, unit.get("outdoor"))
            if not math.isfinite(outside):
                return None
            if outside >= self.parent.settings.cold_below:
                continue
            outdoor = min(outdoor, outside)
            for zone_index, zone in enumerate(unit["zones"]):
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None or not math.isfinite(state["temperature_k"]):
                    return None
                temperatures[(index, zone_index)] = state["temperature_k"]
        return (temperatures, outdoor) if temperatures else None

    def warm_supply_reset(self, baseline, obs):
        temperatures = []
        outdoor = -math.inf
        for unit in baseline.ahus:
            outside = self.outdoor_temperature(baseline, obs, unit.get("outdoor"))
            if not math.isfinite(outside) or outside < self.parent.settings.warm_above:
                return 0.0
            outdoor = max(outdoor, outside)
            for zone in unit["zones"]:
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None or not math.isfinite(state["temperature_k"]):
                    return 0.0
                temperatures.append(state["temperature_k"])
        if not temperatures:
            return 0.0
        hottest = max(temperatures)
        features = (1.0, self.bounded((outdoor - 290.0) / 20.0),
                    self.bounded((hottest - baseline.comfort[1]) / 3.0),
                    self.bounded((hottest - min(temperatures)) / 5.0))
        return min(6.0, max(0.0, 4.0 * sum(w * x for w, x in zip(self.weights[12:], features))))

    @staticmethod
    def outdoor_temperature(baseline, obs, index):
        raw = baseline._value(obs, index)
        return raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, index)

    @staticmethod
    def bounded(value):
        return min(1.0, max(-1.0, value))
