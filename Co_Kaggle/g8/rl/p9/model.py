"""Physics-informed residual policy; no scenario IDs or future weather."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Settings:
    cold_capacity: float = .55
    heat_margin: float = 1.1
    heat_gain: float = .35
    setback: float = 2.0
    valve_floor: float = .25
    valve_weighting: bool = True
    cooling_margin: float = 1.25
    cooling_gain: float = .30
    cold_cooling_gain: float = .25
    cold_cooling_margin: float = .65
    water_min_k: float = 350.
    water_min_bar: float = 20.
    economizer: bool = True
    cold_enabled: bool = True
    warm_enabled: bool = False

    def __post_init__(self):
        bounds = {"cold_capacity": (.55, 3.16), "heat_margin": (0., 1.5),
                  "heat_gain": (.05, 1.), "setback": (0., 8.),
                  "valve_floor": (.05, 1.), "cooling_margin": (0., 1.5),
                  "cooling_gain": (.05, 1.), "cold_cooling_gain": (.05, 1.), "cold_cooling_margin": (0., 1.5),
                  "water_min_k": (310., 350.), "water_min_bar": (1., 20.)}
        for name, (lo, hi) in bounds.items():
            value = getattr(self, name)
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError(f"Invalid P9 {name}")
        for name in ("valve_weighting", "economizer", "cold_enabled", "warm_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid P9 {name}")


@dataclass(frozen=True)
class PlantActor:
    parent: object
    settings: Settings = Settings()

    def apply(self, baseline, obs, nominal):
        s = self.settings
        action = self.parent.apply(baseline, obs, nominal)
        if not (s.cold_enabled or s.warm_enabled):
            return action
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return action
        occupied = max(now, soon) >= .5
        low, high = baseline.comfort
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            return action
        heat_target = low + min(s.heat_margin, (high-low)/2) if occupied else low-s.setback

        plans = []
        for unit in baseline.ahus:
            outside = baseline._value(obs, unit.get("outdoor"))
            if not 210 <= outside <= 330:
                outside = baseline._outdoor_temperature(obs, unit.get("outdoor"))
            zones = unit["zones"]
            if (not math.isfinite(outside) or not zones or unit["pressure"] is None
                    or unit["supply"] is None or any(z["damper"] is None for z in zones)):
                return action
            states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
            if any(state is None for state in states):
                return action
            temps = [state["temperature_k"] for state in states]
            if not all(math.isfinite(t) for t in temps):
                return action
            cold = s.cold_enabled and outside < 275.
            warm = s.warm_enabled and outside >= 290.
            if not (cold or warm):
                continue
            # Avoid removing active reheat on mixed warm AHUs.
            if warm and any(state["heating_error_k"] > 0 for state in states):
                continue
            cool_target = high - min(s.cold_cooling_margin if cold else s.cooling_margin, (high-low)/2)
            heat = [max(0., heat_target-t) if cold and z["valve"] is not None
                    and baseline.water_run is not None and baseline.water_supply is not None
                    else 0. for z,t in zip(zones,temps)]
            cool = [max(0., t-cool_target) if occupied else 0. for t in temps]
            # Escalate heating only as error grows. Small errors use less air
            # and keep water available for zones with larger thermal deficits.
            hf = [min(s.cold_capacity, s.heat_gain * e) for e in heat]
            cf = [min(3.16, (s.cold_cooling_gain if cold else s.cooling_gain) * e) for e in cool]
            heating = max(heat) > 0
            sat = 305. if heating or max(cool) == 0 else 285.
            # Free cooling: preserve approximate delivered SAT and reduce coil
            # work. Do not economize during reheat or when outdoor air is warm.
            recirc = 1.
            room = sum(temps)/len(temps)
            if (s.economizer and not heating and max(cool)>0 and
                    270. <= outside < sat < room):
                recirc = 2 * min(.7, max(.15, (sat-outside)/(room-outside))) - 1
            flow = [max(h,c) for h,c in zip(hf,cf)]
            demand = max(flow)
            pressure = min(2000., 200.*max(1.,demand)**2)
            plans.append((unit, heat, flow, pressure, sat, recirc))
        if not plans:
            return action
        continuous = action["continuous_action"].copy()
        discrete = action["discrete_action"].copy()
        worst = max(max(plan[1]) for plan in plans)
        # Across AHUs, don't modify existing parent water requests. Cold
        # overrides share a consistent normalization based on maximum deficit.
        untouched_heat = baseline.water_run is not None and bool(discrete[baseline.water_run]) and any(
            discrete[u["run"]] and any(z["valve"] is not None and continuous[z["valve"]]>-1.
                                       for z in u["zones"])
            for u in baseline.ahus if not any(u is p[0] for p in plans))
        for unit, heat, flow, pressure, sat, recirc in plans:
            demand = max(flow)
            scale = math.sqrt(200./pressure)
            discrete[unit["run"]] = int(demand > 0)
            continuous[unit["pressure"]] = pressure/1000.-1. if demand>0 else -1.
            continuous[unit["supply"]] = (sat-295.)/10.
            if unit.get("recirc") is not None:
                continuous[unit["recirc"]] = recirc
            for z,e,q in zip(unit["zones"],heat,flow):
                continuous[z["damper"]] = 2*min(1.,q*scale)-1.
                if z["valve"] is not None:
                    fraction = 0.
                    if e>0:
                        fraction = max(s.valve_floor,e/worst) if s.valve_weighting and not untouched_heat else 1.
                    continuous[z["valve"]] = 2*fraction-1.
        if baseline.water_run is not None:
            discrete[baseline.water_run] = int(worst>0 or untouched_heat)
            if worst>0:
                # Reset only when the cold override owns the entire plant.
                # Larger errors restore full P8 capacity; keep untouched AHUs safe.
                k = min(350., s.water_min_k + 8.*worst)
                bar = min(20., s.water_min_bar + 6.*worst)
                for idx,value in ((baseline.water_supply,(k-330.)/20.),
                                  (baseline.water_pressure,bar/10.-1.)):
                    if idx is not None:
                        continuous[idx] = max(continuous[idx],value) if untouched_heat else value
            elif not untouched_heat:
                for idx in (baseline.water_supply, baseline.water_pressure):
                    if idx is not None:
                        continuous[idx] = -1.
        return {"continuous_action": continuous, "discrete_action": discrete}
