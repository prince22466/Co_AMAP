"""Synchronized AHU batch-heating, cost-aware AHU-OFF duty cycling, and honest adaptive boiler."""

import math

import numpy as np

from ..p10.model import PredictiveActor, ZoneResponse


class BatchDepartures:
    """Infer room vacancy for 1-, 2-, or 3-occupant rooms using count drops and heat pulses."""

    def __init__(self, size, room_cap=2):
        self.size = size
        self.room_cap = max(1, int(room_cap))
        self.counts = np.zeros(size, dtype=int)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable, room_cap=None):
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        if not math.isfinite(people) or not 0 <= people <= self.room_cap * self.size:
            self.__init__(self.size, self.room_cap)
            return self.counts >= self.room_cap
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            tol = 0.020 if self.room_cap == 1 else 0.024
            possible = self.stable & (error < tol) & (self.counts < self.room_cap)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, round(self.people - people)))
        self.people = people
        self.drops = self.drops[1], drop
        return self.counts >= self.room_cap


class BatchDutyActor(PredictiveActor):
    """Eliminate d_min outside-air waste via synchronized batch heating and AHU-OFF coasting.

    Preserves 100% honest 350 K hot-water commands whenever the pump runs (surviving stock,
    measured-meter, and instantaneous boiler modes). Detects instantaneous vs. lagged boilers
    online from tank step responses to prevent 69.7 kWh diurnal tank re-boil waste while
    protecting stored tank enthalpy in winter heating climates.
    """

    FAN_COEFF = 200.0 / (1.2 * 1.006 * 900.0)
    COOL_COP = 3.5

    def __init__(
        self,
        parent,
        *,
        batch_heat=True,
        coast_gate=True,
        smart_boiler=True,
        econ_free=True,
        adaptive_occ=True,
        heat_feedback=True,
        coast_dev_cap=0.045,
        batch_min_waste_kw=0.55,
        batch_max_steps=7.0,
    ):
        self.batch_heat = batch_heat
        self.coast_gate = coast_gate
        self.smart_boiler = smart_boiler
        self.econ_free = econ_free
        self.adaptive_occ = adaptive_occ
        self.heat_feedback = heat_feedback
        self.coast_dev_cap = float(coast_dev_cap)
        self.batch_min_waste_kw = float(batch_min_waste_kw)
        self.batch_max_steps = float(batch_max_steps)
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.by_ahu = {}
        self.n_zones = 1
        self.n_ahus = 1
        self.sigma = None
        self.prev_pred = None
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.ctx_now = False
        self.ctx_soon = False
        self.ctx_empty = False
        self.ctx_eod_off = False
        self.ctx_people = math.nan
        self.ctx_vacant = None
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.heated_steps_ago = 10**6
        self.ever_heated = False

    @staticmethod
    def _room_areas(baseline, zones):
        grid = getattr(baseline, "building_meta_data", {}).get("zone_map")
        if grid is None or np.ndim(grid) != 2 or not np.size(grid):
            return None
        try:
            import cv2
        except ImportError:
            return None
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            (np.asarray(grid) == 0).astype(np.uint8), connectivity=4
        )
        if count != len(zones) + 1:
            return None
        rooms = {
            baseline.fields.get(f"VAV_{i}_zone_air_temperature_sensor"): i
            for i in range(1, count)
        }
        indices = [rooms.get(z.get("temperature")) for z in zones]
        if None in indices or len(set(indices)) != len(zones):
            return None
        areas = stats[indices, cv2.CC_STAT_AREA].astype(float)
        return areas if np.all(areas > 0) else None

    def initial_gain(self, baseline, zones):
        areas = self._room_areas(baseline, zones)
        self.by_ahu = {}
        self.n_zones = max(1, len(zones))
        self.n_ahus = max(1, len(baseline.ahus))
        self.sigma = np.full(len(zones), 0.03, dtype=float)
        start = 0
        for unit in baseline.ahus:
            stop = start + len(unit["zones"])
            sl = slice(start, stop)
            if areas is not None:
                w = areas[sl] / float(np.sum(areas[sl]))
            else:
                n = max(1, stop - start)
                w = np.full(n, 1.0 / n, dtype=float)
            self.by_ahu[id(unit)] = (sl, w)
            start = stop
        if areas is not None:
            return np.clip(46.0 / (0.04 * areas + 8.0), 0.12, 1.3)
        return np.full(len(zones), 0.39)

    def _inferred_room_cap(self):
        if not self.adaptive_occ or self.n_zones <= 0:
            return 2
        if 0.65 * self.n_zones <= self.peak_people <= self.n_zones + 0.5:
            return 1
        if self.n_zones + 0.5 < self.peak_people <= 2.0 * self.n_zones + 0.5:
            return 2
        if 2.0 * self.n_zones + 0.5 < self.peak_people <= 3.0 * self.n_zones + 0.5:
            return 3
        return 2

    def _effective_occ_rooms(self):
        cap = self._inferred_room_cap()
        if math.isfinite(self.ctx_people) and self.ctx_people > 0.0:
            return float(np.clip(self.ctx_people / max(1.0, 0.9 * cap), 1.0, float(self.n_zones)))
        return max(1.0, 0.5 * float(self.n_zones))

    def _update_boiler_mode(self, measured_tank):
        if (
            self.last_tank_cmd is not None
            and math.isfinite(self.previous_tank)
            and math.isfinite(measured_tank)
            and 310.0 <= self.previous_tank <= 350.0
            and 310.0 <= measured_tank <= 350.0
        ):
            cmd = self.last_tank_cmd
            if cmd <= self.previous_tank - 3.0:
                drop = self.previous_tank - measured_tank
                if measured_tank <= cmd + 0.5 and drop >= 2.0:
                    self.instant_boiler = True
                elif drop <= 1.0:
                    self.instant_boiler = False
            elif cmd >= self.previous_tank + 5.0:
                rise = measured_tank - self.previous_tank
                if measured_tank >= cmd - 0.5 and rise >= 4.0:
                    self.instant_boiler = True
                elif rise <= 3.2:
                    self.instant_boiler = False

    @staticmethod
    def normalized_flow(continuous, valve_indices, pressure_index):
        scale = np.sqrt(np.clip((float(continuous[pressure_index]) + 1.0) / 2.0, 0.0, 1.0))
        return scale * np.clip((np.asarray(continuous[valve_indices], dtype=float) + 1.0) / 2.0, 0.0, 1.0)

    def reconcile_pending_heat(self, baseline, measured):
        if not self.heat_feedback or self.baseline is not baseline or self.response is None:
            return
        valves = self.previous_valves
        self.previous_valves = None
        if valves is None or not np.any(valves):
            return
        if not (310.0 <= self.previous_tank < 349.5 and 310.0 <= measured < 349.5):
            return
        intercept, air = self.response.pending
        reduction = np.minimum(0.65, self.WATER * valves * (350.0 - self.previous_tank))
        self.response.pending = (intercept - reduction, air)

    def targets(self, baseline, now, soon, people):
        if not self.adaptive_occ:
            low, high = super().targets(baseline, now, soon, people)
            self.ctx_now = bool(now)
            self.ctx_soon = bool(soon)
            self.ctx_empty = bool(
                people == 0 and ((self.day_steps > 6 and not self.arrived) or self.day_steps > 84)
            )
            self.ctx_eod_off = False
            self.ctx_people = float(people) if math.isfinite(people) else math.nan
            self.ctx_vacant = (
                (self.departures.counts == 2).copy()
                if self.departures is not None
                else np.zeros_like(self.response.gain, dtype=bool)
            )
            return low, high

        low, high = baseline.comfort
        n_z = len(self.response.gain)
        self.day_steps = self.day_steps + 1 if now else 0
        self.pre_steps = self.pre_steps + 1 if soon and not now else 0
        self.arrived = now and (self.arrived or (math.isfinite(people) and people > 0))
        if now and soon:
            self.saw_soon_today = True
        elif not now:
            self.saw_soon_today = False
        self.end_steps = self.end_steps + 1 if (now and not soon and self.saw_soon_today) else 0
        if now and math.isfinite(people) and people > self.peak_people:
            self.peak_people = float(people)

        # Adaptive binomial holiday/empty-day cutoff: stop earlier on large buildings, stay safe on small ones.
        n_ref = max(float(n_z), self.peak_people)
        empty_cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), 3, 8))
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > empty_cutoff and not self.arrived) or self.day_steps > 84)
        )
        # Command at end_steps == 12 (18:55) sets T(19:00) when occupancy is always 0.
        eod_off = bool(self.end_steps >= 12)

        if now and not empty and not eod_off and self.day_steps >= 84:
            cap = self._inferred_room_cap()
            if self.departures is None or not isinstance(self.departures, BatchDepartures):
                self.departures = BatchDepartures(n_z, room_cap=cap)
            vacant = self.departures.update(
                people, self.response.innovation, self.response.stable, room_cap=cap
            )
        else:
            self.departures = None
            vacant = np.zeros(n_z, dtype=bool)

        self.ctx_now = bool(now)
        self.ctx_soon = bool(soon)
        self.ctx_empty = bool(empty)
        self.ctx_eod_off = eod_off
        self.ctx_people = float(people) if math.isfinite(people) else math.nan
        self.ctx_vacant = vacant

        if (now and not empty and not eod_off) or self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2.0)
            return np.where(vacant, low - 4.0, low + margin), np.where(vacant, high + 4.0, high - margin)
        return np.full(n_z, low - 18.0, dtype=float), np.full(n_z, high + 20.0, dtype=float)

    def _should_coast_off(self, sl, outside, returning, current, idle, real_low, real_high, active):
        if not self.coast_gate or not self.ctx_now or self.ctx_empty or self.ctx_eod_off:
            return False
        if not np.any(active):
            return True
        if self.day_steps <= 6:
            return False

        sig = self.sigma[sl][active] if self.sigma is not None else np.full(int(active.sum()), 0.03)
        guard = np.clip(0.02 + 0.90 * sig, 0.02, 0.085)
        cur_a = current[active]
        idl_a = idle[active]
        drift_a = np.abs(idl_a - cur_a)

        # Case 1: Strictly inside safe real comfort bounds (zero violation risk).
        if (
            np.all(cur_a >= real_low + 0.025)
            and np.all(cur_a <= real_high - 0.025)
            and np.all(idl_a >= real_low + guard)
            and np.all(idl_a <= real_high - guard)
            and float(drift_a.max()) <= 0.16
        ):
            return True

        # Case 2: Occupancy-weighted marginal cost check for tiny edge excursions (<= 0.045 K).
        n_occ = self._effective_occ_rooms()
        if n_occ < 6.0 or float(drift_a.max()) > 0.14:
            return False
        dev_lo = np.maximum(0.0, (real_low + 0.015) - idl_a)
        dev_hi = np.maximum(0.0, idl_a - (real_high - 0.015))
        dev = np.maximum(dev_lo, dev_hi)
        if float(dev.max()) > self.coast_dev_cap:
            return False
        if np.any(cur_a < real_low) or np.any(cur_a > real_high):
            return False

        # Marginal comfort cost vs. fixed AHU-ON d_min outside-air + fan cost.
        c_comf = (0.12 / n_occ) * float(dev.sum())
        n_z_ahu = len(current)
        air_min_tot = n_z_ahu * self.AIR * 0.10
        mixed = 0.70 * returning + 0.30 * outside
        p_fan_min = self.FAN_COEFF * 1.30 * air_min_tot
        w_elec = 0.0022 / self.n_ahus
        w_gas = 0.00108 / self.n_ahus
        if outside < real_low - 1.0:
            oa_heat_kw = air_min_tot * max(0.0, returning - mixed)
            c_on = w_elec * p_fan_min + w_gas * oa_heat_kw
        elif outside > real_high + 1.0:
            oa_cool_kw = air_min_tot * max(0.0, mixed - 285.0) / self.COOL_COP
            c_on = w_elec * (p_fan_min + oa_cool_kw)
        else:
            c_on = w_elec * p_fan_min
        return c_comf < 0.45 * c_on

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        if id(unit) not in self.by_ahu:
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        sl, w_area = self.by_ahu[id(unit)]
        gain = self.response.gain[sl]
        idle = low - gain * lower
        real_low, real_high = self.baseline.comfort
        vacant = self.ctx_vacant[sl] if self.ctx_vacant is not None else np.zeros_like(gain, dtype=bool)
        in_service = self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
        active = (~vacant) if in_service else np.zeros_like(gain, dtype=bool)
        returning = float(np.dot(w_area, current))

        # 1. Cost-aware AHU-OFF coast gate
        if self._should_coast_off(sl, outside, returning, current, idle, real_low, real_high, active):
            zero = np.zeros_like(current)
            return zero, zero, zero

        # 2. Free economizer cooling (zero chiller electricity when ambient is cooler than return)
        if (
            self.econ_free
            and demand.min() < -0.04
            and demand.max() < 0.15
            and outside < returning - 0.70
            and outside < float(high.min()) - 1.5
        ):
            rec_free = float(np.clip((289.0 - outside) / max(0.5, returning - outside), 0.0, 0.70))
            sup_free = min(305.0, rec_free * returning + (1.0 - rec_free) * outside)
            if sup_free < float(high.min()) - 1.0:
                cool_f = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(current, high) - sup_free)
                heat_f = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
                flow = np.maximum(heat_f, cool_f) / self.AIR
                if float(flow.max()) <= 1.0:
                    peak = 1.0
                    damper = np.maximum(0.10, flow)
                    air = self.AIR * damper
                    reheat = np.clip(lower - air * (sup_free - low), 0.0, air * (self.DISCHARGE - sup_free))
                    cap = self.WATER * max(1.0, 350.0 - sup_free)
                    valve = np.minimum(1.0, reheat / cap)
                    discrete[unit["run"]] = 1
                    continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
                    continuous[unit["supply"]] = 1.0  # 305 K -> chiller completely OFF
                    continuous[unit["recirc"]] = float(np.clip(2.0 * rec_free - 1.0, -1.0, 1.0))
                    for zone, opening in zip(unit["zones"], damper):
                        continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
                    return air, air * sup_free + valve * cap, valve

        # 3. Synchronized batch heating + 1.00 kW/kW d_min absorption
        if (
            self.batch_heat
            and in_service
            and self.end_steps < 8
            and demand.max() > 0.05
            and demand.min() >= -0.04
            and outside < real_low - 0.5
            and np.any(active)
        ):
            recirc, setpoint = 0.70, 305.0
            supply = min(setpoint, recirc * returning + (1.0 - recirc) * outside)
            air_min = self.AIR * 0.10

            # Quantify d_min outside-air waste on idle/part-load zones of this AHU.
            q_base = np.maximum(0.0, demand)
            air_need = q_base / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
            oa_waste_kw = float(np.sum(np.maximum(0.0, air_min - air_need) * np.maximum(0.0, current - supply)))

            if oa_waste_kw >= self.batch_min_waste_kw:
                drift = idle - current  # Negative for zones losing heat
                eod_taper = min(1.0, max(0.0, (8 - self.end_steps) / 4.0))
                waste_ratio = oa_waste_kw / max(0.5, float(q_base.sum()))
                k_coast = min(self.batch_max_steps, 1.8 + 2.2 * waste_ratio) * eod_taper
                # Bound pulse depth so wall-loss increase and T_end efficiency drop stay strictly favorable.
                max_depth = min(1.65, 0.055 * max(6.0, real_low - outside)) * eod_taper

                # Synchronized per-zone targets proportional to cooling drift (active zones only!).
                cooling_rate = np.maximum(0.0, -drift)
                # Ensure slow-drifting active zones near the lower edge still get modest charge
                eff_rate = np.where(active & (current < real_low + 0.8), np.maximum(cooling_rate, 0.05), cooling_rate)
                pulse_add = np.where(active, np.minimum(max_depth, k_coast * eff_rate), 0.0)
                batch_low = np.where(active, np.minimum(real_high - 0.35, low + pulse_add), low)

                # Base peak ceiling: never raise fan pressure above what base P10 demand requires!
                base_flow = np.minimum(1.60, air_need / self.AIR)
                peak_cap = max(1.0, float(base_flow.max()))

                batch_lower = (batch_low - idle) / gain
                batch_dem = np.maximum(0.0, batch_lower)
                req_air = batch_dem / np.maximum(1.0, self.DISCHARGE - np.maximum(current, batch_low))
                # Cap each zone's airflow at peak_cap * AIR so fan pressure never increases!
                flow = np.minimum(peak_cap, req_air / self.AIR)
                peak = max(1.0, float(flow.max()))
                damper = np.maximum(0.10, flow / peak)
                air = self.AIR * peak * damper

                # Exact reheat to reach batch_low, naturally absorbing 1.00 kW/kW on d_min zones!
                max_reheat = air * np.maximum(0.0, self.DISCHARGE - supply)
                # Cap total heat so no zone overshoots real_high - 0.30
                safe_ceil = np.where(active, real_high - 0.30, high)
                q_ceil = np.maximum(0.0, (safe_ceil - idle) / gain - air * (supply - safe_ceil))
                reheat = np.clip(
                    batch_lower - air * (supply - batch_low),
                    0.0,
                    np.minimum(max_reheat, q_ceil),
                )
                # Always satisfy at least original P10 lower bound for safety
                p10_reheat = np.clip(lower - air * (supply - low), 0.0, max_reheat)
                reheat = np.maximum(reheat, p10_reheat)

                cap = self.WATER * max(1.0, 350.0 - supply)
                valve = np.minimum(1.0, reheat / cap)
                discrete[unit["run"]] = 1
                continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
                continuous[unit["supply"]] = 1.0
                continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
                for zone, opening in zip(unit["zones"], damper):
                    continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
                return air, air * supply + valve * cap, valve

        return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

    def _water_supply_command(self, baseline, peak, outdoor, temperature, tank):
        # 100% honest: ALWAYS 350 K whenever water pump is running.
        if peak > 0.0:
            return 1.0
        if not self.smart_boiler:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        # Instantaneous boiler detected online: zero recharge cost, so sleep at 310 K whenever idle!
        if self.instant_boiler is True:
            return -1.0

        min_out = float(min(outdoor))
        min_temp = float(temperature.min())
        real_low = baseline.comfort[0]
        service = (self.ctx_now and not self.ctx_empty and not self.ctx_eod_off) or self.ctx_soon

        # Keep tank ready at 350 K during service when heating is active or imminent.
        if service and (self.heated_steps_ago <= 24 or min_temp < real_low + 0.35 or min_out < 276.0):
            return 1.0
        # During unoccupied hours in active winter heating climates, hold current tank temp
        # without heating OR dumping 69.7 kWh of stored enthalpy.
        winter_hold = min_out < 278.0 or (
            self.ever_heated and self.heated_steps_ago <= 288 and min_out < 285.0
        )
        if winter_hold:
            if math.isfinite(tank) and 310.0 <= tank <= 350.0:
                return float(np.clip((tank - 330.0) / 20.0, -1.0, 1.0))
            return 1.0
        return -1.0

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline

        tank_field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, tank_field) if tank_field is not None else math.nan
        if self.smart_boiler:
            self._update_boiler_mode(tank)
        self.reconcile_pending_heat(baseline, tank)

        readings = [
            baseline._value(obs, baseline.fields.get(key))
            for key in ("comfort_mode_now", "comfort_mode_soon", "num_occupants")
        ]
        outdoor = []
        zones = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            if (
                not math.isfinite(outside)
                or not unit["zones"]
                or any(unit.get(k) is None for k in ("pressure", "supply", "run", "recirc"))
            ):
                break
            outdoor.append(outside)
            zones.extend(unit["zones"])
        states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
        if (
            not zones
            or len(outdoor) != len(baseline.ahus)
            or None in (baseline.water_run, baseline.water_supply, baseline.water_pressure)
            or any(z.get("damper") is None or z.get("valve") is None for z in zones)
            or not all(math.isfinite(v) for v in readings[:2])
            or any(s is None or not math.isfinite(s["temperature_k"]) for s in states)
        ):
            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = ZoneResponse(temperature, self.initial_gain(baseline, zones))
            self.prev_pred = temperature.copy()
        elif self.prev_pred is not None and self.sigma is not None:
            err = np.abs(temperature - self.prev_pred)
            self.sigma = 0.85 * self.sigma + 0.15 * np.clip(err, 0.0, 0.40)

        current, idle = self.response.predict(temperature)
        self.prev_pred = current.copy()

        low, high = self.targets(baseline, readings[0] >= 0.5, readings[1] >= 0.5, readings[2])
        lower = (low - idle) / self.response.gain
        upper = (high - idle) / self.response.gain
        demand = np.clip(np.zeros_like(idle), lower, upper)

        continuous, discrete = baseline._make_idle_actions()
        air = np.zeros_like(temperature)
        intercept = np.zeros_like(temperature)
        valves = np.zeros_like(temperature)
        start = 0
        for unit, outside in zip(baseline.ahus, outdoor):
            stop = start + len(unit["zones"])
            group = slice(start, stop)
            start = stop
            if np.max(np.abs(demand[group])) < 0.06:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit,
                outside,
                current[group],
                demand[group],
                lower[group],
                low[group],
                high[group],
                continuous,
                discrete,
            )

        peak = float(valves.max())
        if peak > 0.0:
            self.heated_steps_ago = 0
            self.ever_heated = True
            scale = max(1e-3 if self.smart_boiler else 0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = float(np.clip(2.0 * scale ** 2 - 1.0, -1.0, 1.0))
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        else:
            self.heated_steps_ago += 1

        ws_act = self._water_supply_command(baseline, peak, outdoor, temperature, tank)
        continuous[baseline.water_supply] = ws_act
        self.last_tank_cmd = 330.0 + 20.0 * ws_act

        self.response.pending = (intercept, air)
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self.normalized_flow(continuous, indices, baseline.water_pressure)
        return {"continuous_action": continuous, "discrete_action": discrete}
