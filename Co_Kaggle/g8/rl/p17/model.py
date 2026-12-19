"""Adaptive thermal dynamics, optimal recovery, arrival/departure occupancy, and honest boiler standby."""

import math

import numpy as np

from ..p10.model import PredictiveActor, ZoneResponse


class AdaptiveZoneResponse(ZoneResponse):
    """Per-zone online estimation of gain, thermal momentum, and 1-step error."""

    MEM_MIN = 0.30
    MEM_MAX = 0.78
    MEM_LR = 0.12
    SIGMA_INIT = 0.03
    SIGMA_ALPHA = 0.15

    def __init__(self, temperature, gain, *, adapt_memory=True):
        super().__init__(temperature, gain)
        self.adapt_memory = adapt_memory
        self.memory = np.full_like(temperature, self.MEMORY, dtype=float)
        self.sigma = np.full_like(temperature, self.SIGMA_INIT, dtype=float)
        self.prev_current = None
        self.steps = 0

    def predict(self, temperature, *, skip_adapt=False):
        if self.prev_current is not None and not skip_adapt:
            err = np.abs(temperature - self.prev_current)
            self.sigma += self.SIGMA_ALPHA * (np.minimum(0.40, err) - self.sigma)

        intercept, conductance = self.observed
        power = intercept - conductance * temperature
        change = power - self.last_power
        delta = temperature - self.last

        if self.adapt_memory and self.steps >= 2 and not skip_adapt:
            mem_mask = (np.abs(self.last_delta) > 0.04) & (np.abs(change) < 0.08)
            mem_num = delta - self.gain * change
            mem_sample = np.divide(mem_num, self.last_delta, out=self.memory.copy(), where=mem_mask)
            mem_weight = np.where(
                mem_mask, self.MEM_LR * np.minimum(1.0, (self.last_delta / 0.15) ** 2), 0.0
            )
            self.memory += mem_weight * (np.clip(mem_sample, self.MEM_MIN, self.MEM_MAX) - self.memory)

        response = delta - self.memory * self.last_delta
        self.innovation = response / self.gain - change
        self.stable = (np.abs(change) < 0.06) & (np.abs(delta) < 0.15)

        if not skip_adapt:
            sample = np.divide(response, change, out=self.gain.copy(), where=np.abs(change) > 0.05)
            weight = 0.6 * np.minimum(1.0, (change / 1.1) ** 2)
            self.gain += weight * (np.clip(sample, 0.07, 1.3) - self.gain)

        intercept, conductance = self.pending
        trend = self.memory * delta + self.gain * (intercept - conductance * temperature - power)
        current = temperature + trend / (1.0 + self.gain * conductance)
        pending_power = intercept - conductance * current
        idle = current + self.memory * (current - temperature) - self.gain * pending_power
        self.last, self.last_delta, self.last_power = temperature, delta, power
        self.observed = self.pending
        self.prev_current = current.copy()
        self.steps += 1
        return current, idle


class AdaptiveDepartures:
    """Infer room vacancy for 1-, 2-, or 3-occupant rooms from count drops and heat pulses."""

    def __init__(self, size, room_cap=2):
        self.size = size
        self.room_cap = max(1, int(room_cap))
        self.counts = np.zeros(size, dtype=int)
        self.arrivals = np.zeros(size, dtype=int)
        self.people = None
        self.drops = (0, 0)
        self.rises = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)
        self.morning_clean_steps = 0

    def observe_morning(self, people, innovation, stable, room_cap=None):
        """Track high-confidence morning +0.07 kW arrival pulses (non-invasive until 13:00)."""
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        if not math.isfinite(people) or not 0 <= people <= self.room_cap * self.size:
            return
        if self.rises[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse - 0.07)
            possible = self.stable & (error < 0.020) & (self.arrivals < self.room_cap)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.rises[0]]]
            self.arrivals[best] += 1
        if np.all(stable):
            self.morning_clean_steps += 1
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        rise = 0 if self.people is None else int(max(0, round(people - self.people)))
        self.people = people
        self.rises = self.rises[1], rise

    def update(self, people, innovation, stable, room_cap=None):
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        max_people = self.room_cap * self.size
        if not math.isfinite(people) or not 0 <= people <= max_people:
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


class AdaptiveThermalActor(PredictiveActor):
    """Adaptive thermal predictor, glide-path recovery, uncertainty margins, and honest standby."""

    def __init__(
        self,
        parent,
        *,
        adapt_memory=True,
        adaptive_margin=True,
        adaptive_recovery=True,
        eod_coast=True,
        adaptive_departures=True,
        honest_standby=True,
        cold_tank_hold=True,
        heat_feedback=True,
        econ_free=True,
        margin_floor=0.015,
        margin_k_sigma=1.0,
        margin_min=0.020,
        margin_max=0.11,
        coast_floor=0.015,
        coast_k_sigma=0.85,
        coast_k_drift=0.25,
        buffer_steps=3.0,
        buffer_cap=1.10,
        recovery_eff_heat=0.55,
        recovery_eff_cool=0.55,
        recovery_safety=1,
        standby_cold_outdoor=284.0,
    ):
        self.adapt_memory = adapt_memory
        self.adaptive_margin = adaptive_margin
        self.adaptive_recovery = adaptive_recovery
        self.eod_coast = eod_coast
        self.adaptive_departures = adaptive_departures
        self.honest_standby = honest_standby
        self.cold_tank_hold = cold_tank_hold
        self.heat_feedback = heat_feedback
        self.econ_free = econ_free
        self.margin_floor = margin_floor
        self.margin_k_sigma = margin_k_sigma
        self.margin_min = margin_min
        self.margin_max = margin_max
        self.coast_floor = coast_floor
        self.coast_k_sigma = coast_k_sigma
        self.coast_k_drift = coast_k_drift
        self.buffer_steps = buffer_steps
        self.buffer_cap = buffer_cap
        self.recovery_eff_heat = recovery_eff_heat
        self.recovery_eff_cool = recovery_eff_cool
        self.recovery_safety = recovery_safety
        self.standby_cold_outdoor = standby_cold_outdoor
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.prev_now = None
        self.prev_schedule_flip = False
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.heated_steps_ago = 10**6
        self.ever_heated = False
        self.current_now = False
        self.current_soon = False
        self.current_empty = False
        self.current_eod_off = False
        self.current_vacant = None
        self.current_margin = None
        self.current_tank = math.nan

    def initial_gain(self, baseline, zones):
        start = 0
        for unit in baseline.ahus:
            stop = start + len(unit["zones"])
            self.slices[id(unit)] = slice(start, stop)
            start = stop
        return super().initial_gain(baseline, zones)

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

    def inferred_room_cap(self, n_zones):
        if not self.adaptive_departures or n_zones <= 0:
            return 2
        if 0.65 * n_zones <= self.peak_people <= n_zones + 0.5:
            return 1
        if n_zones + 0.5 < self.peak_people <= 2.0 * n_zones + 0.5:
            return 2
        if 2.0 * n_zones + 0.5 < self.peak_people <= 3.0 * n_zones + 0.5:
            return 3
        return 2

    def zone_margins(self, band_width):
        half = band_width / 2.0
        if not self.adaptive_margin:
            return np.full_like(self.response.sigma, min(0.10, half))
        raw = self.margin_floor + self.margin_k_sigma * self.response.sigma
        if self.eod_coast and self.end_steps >= 7:
            raw = 0.75 * raw
        return np.clip(raw, min(self.margin_min, half), min(self.margin_max, half))

    def targets(self, baseline, now, soon, people):
        low, high = baseline.comfort
        n_zones = len(self.response.gain)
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

        if self.adaptive_departures:
            n_ref = max(float(n_zones), self.peak_people)
            cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), 3, 8))
        else:
            cutoff = 6
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > cutoff and not self.arrived) or self.day_steps > 84)
        )
        eod_off = bool(self.eod_coast and self.end_steps >= 12)

        if now and not empty and not eod_off:
            cap = self.inferred_room_cap(n_zones)
            if self.day_steps < 84:
                if self.adaptive_departures:
                    if self.departures is None or not isinstance(self.departures, AdaptiveDepartures):
                        self.departures = AdaptiveDepartures(n_zones, room_cap=cap)
                    self.departures.observe_morning(
                        people, self.response.innovation, self.response.stable, room_cap=cap
                    )
                else:
                    self.departures = None
                vacant = np.zeros(n_zones, dtype=bool)
            else:
                if self.departures is None or not isinstance(self.departures, AdaptiveDepartures):
                    self.departures = AdaptiveDepartures(n_zones, room_cap=cap)
                vacant = self.departures.update(
                    people, self.response.innovation, self.response.stable, room_cap=cap
                )
        else:
            self.departures = None
            vacant = np.zeros(n_zones, dtype=bool)

        margin = self.zone_margins(high - low)
        self.current_now = bool(now)
        self.current_soon = bool(soon)
        self.current_empty = bool(empty)
        self.current_eod_off = eod_off
        self.current_vacant = vacant
        self.current_margin = margin

        if now and not empty and not eod_off:
            return (
                np.where(vacant, low - 4.0, low + margin),
                np.where(vacant, high + 4.0, high - margin),
            )
        if not self.adaptive_recovery and self.pre_steps >= 9:
            return (
                np.full(n_zones, low, dtype=float) + margin,
                np.full(n_zones, high, dtype=float) - margin,
            )
        return (
            np.full(n_zones, low - 18.0, dtype=float),
            np.full(n_zones, high + 20.0, dtype=float),
        )

    def pre_recovery_targets(self, unit, outside, current, idle, sl, baseline):
        """Per-AHU physics-based recovery start and smooth glide-path targets."""
        real_low, real_high = baseline.comfort
        margin = self.current_margin[sl]
        goal_low = real_low + margin
        goal_high = real_high - margin
        steps_left = max(1, 13 - self.pre_steps)

        gain = self.response.gain[sl]
        drift = idle - current
        proj_steps = max(0, steps_left - 1)
        mem = self.response.memory[sl]
        decay_sum = np.where(
            mem < 0.99,
            (1.0 - np.power(mem, proj_steps)) / np.maximum(0.05, 1.0 - mem),
            float(proj_steps),
        )
        proj_idle = idle + drift * decay_sum * 0.5

        deficit = np.maximum(0.0, goal_low - np.minimum(idle, proj_idle))
        excess = np.maximum(0.0, np.maximum(idle, proj_idle) - goal_high)
        if float(deficit.max()) <= 0.0 and float(excess.max()) <= 0.0:
            return None

        air_ref = self.AIR * 1.15
        mixed = 0.70 * float(current.mean()) + 0.30 * outside
        tank_est = self.current_tank if (310.0 <= self.current_tank <= 350.0) else 350.0
        q_heat_max = np.minimum(
            air_ref * np.maximum(1.0, self.DISCHARGE - current),
            self.WATER * max(5.0, tank_est - mixed),
        )
        rate_heat = self.recovery_eff_heat * gain * q_heat_max / (1.0 + gain * air_ref)
        net_heat = np.maximum(0.25, rate_heat - np.maximum(0.0, -drift))

        q_cool_max = air_ref * np.maximum(1.0, current - 285.0)
        rate_cool = self.recovery_eff_cool * gain * q_cool_max / (1.0 + gain * air_ref)
        net_cool = np.maximum(0.25, rate_cool - np.maximum(0.0, drift))

        need_heat = np.ceil(deficit / net_heat)
        need_cool = np.ceil(excess / net_cool)
        steps_needed = int(max(float(need_heat.max()), float(need_cool.max())))
        if steps_needed <= 0:
            return None
        trigger = steps_needed + (self.recovery_safety if steps_needed >= 2 else 0)
        if steps_left > trigger:
            return None

        if steps_left <= 1:
            return goal_low, goal_high
        frac = 1.0 / float(steps_left)
        step_low = np.minimum(goal_low, current + np.maximum(0.0, goal_low - current) * frac)
        step_high = np.maximum(goal_high, current - np.maximum(0.0, current - goal_high) * frac)
        step_low = np.where(idle >= goal_low, goal_low, step_low)
        step_high = np.where(idle <= goal_high, goal_high, step_high)
        return step_low, step_high

    def should_coast(self, unit, current, idle, sl):
        if not self.adaptive_margin or not self.current_now or self.current_empty or self.current_eod_off:
            return False
        real_low, real_high = self.baseline.comfort
        vacant = self.current_vacant[sl]
        active = ~vacant
        if not np.any(active):
            return True
        sigma = self.response.sigma[sl][active]
        drift = np.abs(idle[active] - current[active])
        half = (real_high - real_low) / 2.0
        guard = np.clip(
            self.coast_floor + self.coast_k_sigma * sigma + self.coast_k_drift * drift,
            0.015,
            min(0.14, half),
        )
        c_act = current[active]
        i_act = idle[active]
        return bool(
            np.all(c_act >= real_low + guard)
            and np.all(c_act <= real_high - guard)
            and np.all(i_act >= real_low + guard)
            and np.all(i_act <= real_high - guard)
        )

    def dispatch_ahu(self, unit, outside, current, idle, low, high, sl, continuous, discrete):
        gain = self.response.gain[sl]
        lower = (low - idle) / gain
        upper = (high - idle) / gain
        demand = np.clip(np.zeros_like(idle), lower, upper)
        if float(np.max(np.abs(demand))) < 0.06:
            zero = np.zeros_like(current)
            return zero, zero, zero

        if self.should_coast(unit, current, idle, sl):
            zero = np.zeros_like(current)
            return zero, zero, zero

        returning = float(current.mean())
        # Zero-chiller free economizer cooling when ambient is cooler than return air.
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
                    damper = np.maximum(0.10, flow)
                    air = self.AIR * damper
                    reheat = np.clip(lower - air * (sup_free - low), 0.0, air * (self.DISCHARGE - sup_free))
                    cap = self.WATER * max(1.0, 350.0 - sup_free)
                    valve = np.minimum(1.0, reheat / cap)
                    discrete[unit["run"]] = 1
                    continuous[unit["pressure"]] = -0.8
                    continuous[unit["supply"]] = 1.0
                    continuous[unit["recirc"]] = float(np.clip(2.0 * rec_free - 1.0, -1.0, 1.0))
                    for zone, opening in zip(unit["zones"], damper):
                        continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
                    return air, air * sup_free + valve * cap, valve

        # Physics-gated drift buffer in heating mode ONLY when d_min OA waste justifies batching,
        # strictly capped so fan pressure never increases and tapered to 0 before 19:00.
        if (
            self.buffer_steps > 0.0
            and self.current_now
            and not self.current_empty
            and not self.current_eod_off
            and self.end_steps < 8
            and demand.max() > 0.05
            and demand.min() >= -0.04
            and outside < self.baseline.comfort[0] - 0.5
        ):
            real_low, real_high = self.baseline.comfort
            supply_h = min(305.0, 0.70 * returning + 0.30 * outside)
            air_min = self.AIR * 0.10
            q_base = np.maximum(0.0, demand)
            air_need = q_base / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
            oa_waste = float(np.sum(np.maximum(0.0, air_min - air_need) * np.maximum(0.0, current - supply_h)))
            if oa_waste >= 0.50:
                active = ~self.current_vacant[sl]
                drift = idle - current
                taper = min(1.0, max(0.0, (8 - self.end_steps) / 4.0))
                cap_k = min(self.buffer_cap, 0.05 * max(6.0, real_low - outside)) * taper
                heat_buf = np.where(
                    active & (drift < 0.0),
                    np.minimum(cap_k, self.buffer_steps * taper * (-drift) + 0.5 * self.response.sigma[sl]),
                    0.0,
                )
                buf_low = np.minimum(real_high - 0.35, low + heat_buf)
                buf_lower = (buf_low - idle) / gain
                buf_demand = np.maximum(0.0, buf_lower)
                base_peak = max(1.0, float(np.minimum(1.60, air_need / self.AIR).max()))
                max_heat_q = self.AIR * base_peak * np.maximum(1.0, self.DISCHARGE - np.maximum(current, buf_low))
                demand = np.where(buf_demand > demand, np.maximum(demand, np.minimum(buf_demand, max_heat_q)), demand)
                lower = np.where(buf_lower > lower, np.maximum(lower, np.minimum(buf_lower, max_heat_q)), lower)
                low = np.where(buf_low > low, idle + lower * gain, low)

        return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

    def water_setpoint_action(self, baseline, peak, outdoor, temperature, idle):
        """100% honest boiler setpoint: always 350 K when heating, online instant-vs-lagged aware."""
        if peak > 0.0:
            return 1.0
        if not self.honest_standby:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        if self.instant_boiler is True:
            return -1.0

        real_low = baseline.comfort[0]
        min_out = min(outdoor)
        min_temp = float(temperature.min())
        min_idle = float(idle.min())

        if self.current_soon and not self.current_now:
            if min_idle < real_low + 0.5 or (min_out < self.standby_cold_outdoor and min_temp < real_low + 1.5):
                return 1.0
            if self.cold_tank_hold and self.ever_heated and self.heated_steps_ago <= 288 and min_out < self.standby_cold_outdoor:
                return 1.0
            return -1.0

        if self.current_now and not self.current_empty and not self.current_eod_off:
            if self.heated_steps_ago <= 36 and min_out < 290.0:
                return 1.0
            if min_temp < real_low + 0.4 and min_out < 290.0:
                return 1.0
            return -1.0

        cold_unocc = (
            self.cold_tank_hold
            and min_out < self.standby_cold_outdoor
            and ((self.ever_heated and self.heated_steps_ago <= 288) or min_temp < real_low + 0.5)
        )
        if cold_unocc:
            if math.isfinite(self.current_tank) and 310.0 <= self.current_tank <= 350.0:
                return float(np.clip((self.current_tank - 330.0) / 20.0, -1.0, 1.0))
            return 1.0
        return -1.0

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline

        tank_field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, tank_field)
        self.current_tank = tank
        if self.honest_standby:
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
            self.response = AdaptiveZoneResponse(
                temperature,
                self.initial_gain(baseline, zones),
                adapt_memory=self.adapt_memory,
            )

        now = readings[0] >= 0.5
        soon = readings[1] >= 0.5
        schedule_flip = self.prev_now is not None and now != self.prev_now
        skip = self.prev_schedule_flip and self.adapt_memory
        current, idle = self.response.predict(temperature, skip_adapt=skip)
        self.prev_schedule_flip = schedule_flip
        self.prev_now = now

        low, high = self.targets(baseline, now, soon, readings[2])

        continuous, discrete = baseline._make_idle_actions()
        air = np.zeros_like(temperature)
        intercept = np.zeros_like(temperature)
        valves = np.zeros_like(temperature)
        start = 0
        for unit, outside in zip(baseline.ahus, outdoor):
            stop = start + len(unit["zones"])
            sl = slice(start, stop)
            start = stop
            u_low, u_high = low[sl], high[sl]
            if self.adaptive_recovery and soon and not now:
                rec = self.pre_recovery_targets(unit, outside, current[sl], idle[sl], sl, baseline)
                if rec is None:
                    continue
                u_low, u_high = rec
            air[sl], intercept[sl], valves[sl] = self.dispatch_ahu(
                unit, outside, current[sl], idle[sl], u_low, u_high, sl, continuous, discrete
            )

        peak = float(valves.max())
        if peak > 0.0:
            self.heated_steps_ago = 0
            self.ever_heated = True
            scale = max(1e-3 if self.honest_standby else 0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = float(np.clip(2.0 * scale**2 - 1.0, -1.0, 1.0))
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        else:
            self.heated_steps_ago += 1

        ws_act = self.water_setpoint_action(baseline, peak, outdoor, temperature, idle)
        continuous[baseline.water_supply] = ws_act
        self.last_tank_cmd = 330.0 + 20.0 * ws_act

        self.response.pending = (intercept, air)
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self.normalized_flow(
                continuous, indices, baseline.water_pressure
            )
        return {"continuous_action": continuous, "discrete_action": discrete}
