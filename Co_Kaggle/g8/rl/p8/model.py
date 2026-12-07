"""Load-adaptive bounded AHU dispatch on top of the frozen P7 policy."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Settings:
    cold_below: float = 280.0
    warm_above: float = 290.0
    heating_gain: float = 0.34
    cooling_gain: float = 0.30
    heating_cap: float = 1.65
    cooling_cap: float = 2.0
    margin: float = 0.55
    night_setback: float = 4.0
    cold_feedforward: float = 0.012
    water_min_k: float = 325.0
    water_min_bar: float = 5.0
    water_error_gain: float = 4.0
    water_pressure_gain: float = 4.0
    cooling_sat_reset: float = 3.0
    warm_margin: float = 1.25
    warm_gain: float = 0.30
    warm_escalation_only: bool = True

    def __post_init__(self):
        bounds = {
            "cold_below": (250, 289), "warm_above": (289, 315),
            "heating_gain": (0.05, 1.5), "cooling_gain": (0.05, 1.5),
            "heating_cap": (0.55, 3.16), "cooling_cap": (1, 3.16),
            "margin": (0, 1.5), "night_setback": (0, 10),
            "cold_feedforward": (0, 0.05), "water_min_k": (310, 350),
            "water_min_bar": (0.5, 20), "water_error_gain": (0, 20),
            "water_pressure_gain": (0, 20), "cooling_sat_reset": (0, 10),
            "warm_margin": (0, 1.5), "warm_gain": (0.05, 1.5),
        }
        for name, (lo, hi) in bounds.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"Invalid P8 coefficient: {name}")
        if type(self.warm_escalation_only) is not bool:
            raise ValueError("Invalid warm escalation flag")
        if self.cold_below >= self.warm_above:
            raise ValueError("Overlapping P8 weather gates")


@dataclass(frozen=True)
class LoadActor:
    parent: object
    settings: Settings = Settings()
    cold_enabled: bool = True
    warm_enabled: bool = True

    def apply(self, baseline, obs, nominal):
        s = self.settings
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return self.parent.apply(baseline, obs, nominal)
        occupied = max(now, soon) >= 0.5
        low, high = baseline.comfort
        margin = min(s.margin, (high - low) / 2)
        # Per-AHU routing rather than assuming the first sensor describes every AHU.
        # All observations are validated before applying any partial override.
        plans = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            zones = unit["zones"]
            if not math.isfinite(outside):
                return self.parent.apply(baseline, obs, nominal)
            cold = self.cold_enabled and outside < s.cold_below
            warm = self.warm_enabled and outside >= s.warm_above
            if not (cold or warm):
                continue
            if (not zones or unit["pressure"] is None or unit["supply"] is None
                    or any(z["damper"] is None for z in zones)):
                return self.parent.apply(baseline, obs, nominal)
            states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
            if any(state is None for state in states):
                return self.parent.apply(baseline, obs, nominal)
            if warm and any(state["heating_error_k"] > 0 for state in states):
                continue  # Don't erase P7 reheat in mixed warm-weather loads.
            target_low = low + margin if occupied else low - s.night_setback
            cool_margin = min(s.warm_margin, (high - low) / 2) if warm else margin
            target_high = high - cool_margin if occupied else math.inf
            heat_errors, cool_errors = [], []
            for zone, state in zip(zones, states):
                temp = state["temperature_k"]
                can_heat = cold and zone["valve"] is not None and baseline.water_run is not None and baseline.water_supply is not None
                heat_errors.append(max(0.0, target_low - temp) if can_heat else 0.0)
                cool_errors.append(max(0.0, temp - target_high))
            # Supply-air cooling is not heating. Keep it warm on mixed loads to
            # avoid mechanically cooling air that is immediately reheated.
            worst_heat = max(heat_errors)
            worst_cool = max(cool_errors)
            mixed = worst_heat > 0
            supply_k = (305.0 if mixed or worst_cool == 0 else
                        285.0 + s.cooling_sat_reset * max(0.0, 1.0 - worst_cool / 2.0))
            cool_gain = (s.warm_gain if warm else s.cooling_gain) * (1.0 if not mixed else 0.8)
            heating = [min(s.heating_cap, s.heating_gain * e +
                           (s.cold_feedforward * max(0.0, 275.0 - outside) * min(e, 1.0)))
                       for e in heat_errors]
            cooling = [min(s.cooling_cap, cool_gain * e) for e in cool_errors]
            # Normalized flow at 200 Pa: pressure escalates only when the
            # largest demand cannot be supplied at full damper opening.
            demand = max(max(heating), max(cooling))
            if warm and s.warm_escalation_only and s.warm_gain * worst_cool <= 1.:
                continue
            pressure = min(2000., 200. * max(1., demand) ** 2)
            scale = math.sqrt(200. / pressure)
            plans.append((unit, heating, cooling, worst_heat, pressure, scale, supply_k, demand))
        if not plans:
            return self.parent.apply(baseline, obs, nominal)
        # Preserve P7 on untouched AHUs. If every AHU is overridden, avoid
        # unnecessarily running the expensive parent and start with idle actions.
        if len(plans) == len(baseline.ahus):
            continuous, discrete = baseline._make_idle_actions()
        else:
            result = self.parent.apply(baseline, obs, nominal)
            continuous = result["continuous_action"].copy()
            discrete = result["discrete_action"].copy()
        for unit, heating, cooling, worst_heat, pressure, scale, supply_k, demand in plans:
            discrete[unit["run"]] = int(demand > 0)
            continuous[unit["pressure"]] = pressure / 1000. - 1. if demand > 0 else -1.
            continuous[unit["supply"]] = (supply_k - 295.) / 10.
            if unit.get("recirc") is not None:
                continuous[unit["recirc"]] = 1.  # Equipment caps at 70%.
            for zone, heat, cool in zip(unit["zones"], heating, cooling):
                continuous[zone["damper"]] = 2. * min(1., scale * max(heat, cool)) - 1.
                if zone["valve"] is not None:
                    continuous[zone["valve"]] = 1. if heat > 0 else -1.
        if baseline.water_run is not None:
            # Coordinate the shared water plant over all overridden and untouched
            # AHUs. Untouched active heat keeps P7's boiler settings as a floor.
            untouched_heat = bool(discrete[baseline.water_run]) and any(
                zone["valve"] is not None and continuous[zone["valve"]] > -1.
                and discrete[unit["run"]]
                for unit in baseline.ahus if not any(unit is p[0] for p in plans)
                for zone in unit["zones"]
            )
            worst = max(p[3] for p in plans)
            discrete[baseline.water_run] = int(worst > 0 or untouched_heat)
            if worst > 0:
                water_k = min(350., s.water_min_k + s.water_error_gain * worst)
                bar = min(20., s.water_min_bar + s.water_pressure_gain * worst)
                if baseline.water_supply is not None:
                    v = (water_k - 330.) / 20.
                    continuous[baseline.water_supply] = max(v, continuous[baseline.water_supply]) if untouched_heat else v
                if baseline.water_pressure is not None:
                    v = bar / 10. - 1.
                    continuous[baseline.water_pressure] = max(v, continuous[baseline.water_pressure]) if untouched_heat else v
            elif not untouched_heat:
                for idx in (baseline.water_supply, baseline.water_pressure):
                    if idx is not None:
                        continuous[idx] = -1.
        return {"continuous_action": continuous, "discrete_action": discrete}
