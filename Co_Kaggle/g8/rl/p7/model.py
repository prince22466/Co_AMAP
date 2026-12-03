"""Zone-level policy for airflow, reheat and shared fan pressure."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ZoneActor:
    """Map zone temperature errors to flow at the 200 Pa reference pressure.

    The heating screen couples a damper cap with higher water temperature
    and pressure. This limits cold intake air while increasing reheat.
    """

    cooling_gain: float = 0.22
    heating_gain: float = 0.25
    margin: float = 0.9

    heat_flow_cap: float | None = None
    night_setback: float | None = None

    def __post_init__(self):
        if not (
            0 < self.cooling_gain <= 2
            and 0 < self.heating_gain <= 2
            and 0 <= self.margin <= 2
            and (self.heat_flow_cap is None or 0 < self.heat_flow_cap <= 4)
            and (self.night_setback is None or 0 <= self.night_setback <= 15)
        ):
            raise ValueError("Invalid zone policy coefficients")

    def apply(self, baseline, obs, nominal):
        action = self.zone_action(baseline, obs)
        return nominal if action is None else action

    def zone_action(self, baseline, obs):
        """Return None to request the V23 fallback for incomplete observations."""
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return None
        continuous, discrete = baseline._make_idle_actions()
        result = {"continuous_action": continuous, "discrete_action": discrete}
        low, high = baseline.comfort
        margin = min(self.margin, (high - low) / 2)
        if max(now, soon) < 0.5:
            if self.night_setback is None:
                return result
            low -= self.night_setback
            high, margin = math.inf, 0.0
        for unit in baseline.ahus:
            zones = unit["zones"]
            if (
                not zones
                or unit["pressure"] is None
                or unit["supply"] is None
                or any(z["damper"] is None for z in zones)
            ):
                return None
            cooling, heating = [], []
            for zone in zones:
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None:
                    return None
                temp = state["temperature_k"]
                cooling.append(self.cooling_gain * max(0.0, temp - high + margin))
                can_heat = zone["valve"] is not None and baseline.water_run is not None
                heat = self.heating_gain * max(0.0, low + margin - temp) if can_heat else 0.0
                heating.append(
                    heat if self.heat_flow_cap is None else min(heat, self.heat_flow_cap)
                )
            demand = max(max(cooling), max(heating))
            if demand <= 0:
                continue
            discrete[unit["run"]] = 1
            # At 200 Pa a fully open damper delivers one unit of requested flow.
            # Raise pressure only once a branch saturates, then rescale all dampers.
            pressure = min(2000.0, 200.0 * max(1.0, demand) ** 2)
            scale = math.sqrt(200.0 / pressure)
            continuous[unit["pressure"]] = pressure / 1000.0 - 1.0
            continuous[unit["supply"]] = -1.0 if max(cooling) > 0 else 1.0
            for zone, cool, heat in zip(zones, cooling, heating):
                continuous[zone["damper"]] = 2.0 * min(1.0, scale * max(cool, heat)) - 1.0
                if heat > 0:
                    continuous[zone["valve"]] = 1.0
                    discrete[baseline.water_run] = 1
        if baseline.water_run is not None and discrete[baseline.water_run]:
            continuous[baseline.water_supply] = (
                0.0 if self.heat_flow_cap is None else 1.0
            )  # 330 or 350 K
            if baseline.water_pressure is not None:
                continuous[baseline.water_pressure] = (
                    -0.5 if self.heat_flow_cap is None else 1.0
                )  # 5 or 20 bar
        return result
