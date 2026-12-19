"""Joint economic AHU dispatch: SAT, free economizer flush, mixed-load, adaptive recovery, honest boiler."""

import math

import numpy as np

from ..p10.model import PredictiveActor, ZoneResponse


class EconomicDepartures:
    """Infer room vacancy for 1-, 2-, or 3-occupant rooms from count drops and heat pulses."""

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


class EconomicActor(PredictiveActor):
    """Optimize AHU and plant dispatch using the simulator's physical energy+carbon cost.

    Fixes over initial draft:
    - Removes unconditional cooling storage_credit that overcooled Singapore/Phoenix into higher
      wall heat gain; replaces it with physics-gated morning free-economizer flush (COP ~25-30)
      and wall-loss-checked pre-noon TOU cooling shift.
    - Adds per-AHU adaptive morning recovery (starts early at peak=1.0 on freezing Fairbanks
      mornings, waits until 05:50-05:55 on mild mornings).
    - Adds 1/2/3-occupant vacancy detection, EOD 18:55 free shutoff, and online instantaneous-
      vs.-lagged boiler detection (100% honest 350 K whenever water_run == 1).
    """

    FAN_COEFF = 200.0 / (1.2 * 1.006 * 900.0)
    COOL_COP = 3.5
    GAS_WEIGHT = 0.465
    COMFORT_RATIO = 52.6
    MAX_FLOW_M3_S = 19.5
    SAT_GRID = (285.0, 287.0, 289.0, 291.0, 293.0)
    ECON_RECIRCS = (0.60, 0.45, 0.30, 0.15, 0.0)
    ECON_TARGETS = (285.0, 289.0, 292.0)

    def __init__(
        self,
        parent,
        *,
        econ_dispatch=True,
        smart_boiler=True,
        ahu_off_gate=True,
        pressure_trim=True,
        pre_ramp=True,
        heat_feedback=True,
        adaptive_occ=True,
        econ_flush=True,
        cold_boiler_penalty=18.0,
        off_margin=0.050,
    ):
        self.econ_dispatch = econ_dispatch
        self.smart_boiler = smart_boiler
        self.ahu_off_gate = ahu_off_gate
        self.pressure_trim = pressure_trim
        self.pre_ramp = pre_ramp
        self.heat_feedback = heat_feedback
        self.adaptive_occ = adaptive_occ
        self.econ_flush = econ_flush
        self.cold_boiler_penalty = float(cold_boiler_penalty)
        self.off_margin = float(off_margin)
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.by_ahu = {}
        self.n_zones = 1
        self.n_ahus = 1
        self.err_ema = None
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.ctx_now = False
        self.ctx_soon = False
        self.ctx_empty = False
        self.ctx_eod_off = False
        self.ctx_vacant = None
        self.ctx_tank = math.nan
        self.ctx_hod = math.nan
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.heated_steps_day = 0
        self.heated_yesterday = 0
        self.heated_steps_ago = 10**6
        self.ever_heated = False

    @staticmethod
    def room_areas(baseline, zones):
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
        index = {
            baseline.fields.get(f"VAV_{i}_zone_air_temperature_sensor"): i
            for i in range(1, count)
        }
        labels = [index.get(zone.get("temperature")) for zone in zones]
        if None in labels or len(set(labels)) != len(zones):
            return None
        areas = stats[labels, cv2.CC_STAT_AREA].astype(float)
        return areas if np.all(areas > 0) else None

    @staticmethod
    def _decode_hod(baseline, obs):
        hc = baseline._value(obs, baseline.fields.get("hod_cos_000"))
        hs = baseline._value(obs, baseline.fields.get("hod_sin_000"))
        if math.isfinite(hc) and math.isfinite(hs) and (hc * hc + hs * hs) > 0.25:
            return (math.atan2(hs, hc) % (2.0 * math.pi)) * (24.0 / (2.0 * math.pi))
        return math.nan

    def initial_gain(self, baseline, zones):
        areas = self.room_areas(baseline, zones)
        self.by_ahu = {}
        self.n_zones = max(1, len(zones))
        self.n_ahus = max(1, len(baseline.ahus))
        self.err_ema = np.full(len(zones), 0.04, dtype=float)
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

    def targets(self, baseline, now, soon, people):
        prev_now = self.ctx_now
        if prev_now and not now:
            self.heated_yesterday = self.heated_steps_day
            self.heated_steps_day = 0

        if not self.adaptive_occ:
            low, high = super().targets(baseline, now, soon, people)
            self.ctx_now = bool(now)
            self.ctx_soon = bool(soon)
            self.ctx_empty = bool(
                people == 0 and ((self.day_steps > 6 and not self.arrived) or self.day_steps > 84)
            )
            self.ctx_eod_off = False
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

        n_ref = max(float(n_z), self.peak_people)
        empty_cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), 3, 8))
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > empty_cutoff and not self.arrived) or self.day_steps > 84)
        )
        eod_off = bool(self.end_steps >= 12)

        if now and not empty and not eod_off and self.day_steps >= 84:
            cap = self._inferred_room_cap()
            if self.departures is None or not isinstance(self.departures, EconomicDepartures):
                self.departures = EconomicDepartures(n_z, room_cap=cap)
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
        self.ctx_vacant = vacant

        if now and not empty and not eod_off:
            margin = min(0.10, (high - low) / 2.0)
            return np.where(vacant, low - 4.0, low + margin), np.where(vacant, high + 4.0, high - margin)
        if (not self.pre_ramp) and self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2.0)
            return np.full(n_z, low + margin, dtype=float), np.full(n_z, high - margin, dtype=float)
        return np.full(n_z, low - 18.0, dtype=float), np.full(n_z, high + 20.0, dtype=float)

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        """Per-AHU physics glide-path recovery + free morning economizer flush."""
        real_low, real_high = baseline.comfort
        margin = min(0.06, (real_high - real_low) / 2.0)
        goal_low = real_low + margin
        goal_high = real_high - margin
        steps_left = max(1, 13 - self.pre_steps)
        gain = self.response.gain[sl]
        drift = idle - current

        # Free morning economizer flush: when ambient is cool (e.g., Phoenix/Denver/Atlanta dawn)
        # and rooms are above real_low + 0.8 K, flush thermal mass with 100% outside air (zero chiller!).
        if (
            self.econ_flush
            and 6 <= self.pre_steps <= 11
            and outside < float(current.mean()) - 2.0
            and outside < real_high - 2.5
            and float(current.min()) > real_low + 0.9
            and float(current.max()) > real_low + 1.6
        ):
            flush_low = np.full_like(current, real_low + 0.5)
            flush_high = np.full_like(current, real_low + 0.9)
            return flush_low, flush_high, True

        proj_idle = idle + drift * max(0, steps_left - 1) * 0.45
        deficit = np.maximum(0.0, goal_low - np.minimum(idle, proj_idle))
        excess = np.maximum(0.0, np.maximum(idle, proj_idle) - goal_high)
        if float(deficit.max()) <= 0.0 and float(excess.max()) <= 0.0:
            return None

        air_ref = self.AIR * 1.05
        mixed = 0.70 * float(current.mean()) + 0.30 * outside
        tank_est = self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 350.0
        q_heat = np.minimum(
            air_ref * np.maximum(1.0, self.DISCHARGE - current),
            self.WATER * max(5.0, tank_est - mixed),
        )
        rate_heat = 0.55 * gain * q_heat / (1.0 + gain * air_ref)
        net_heat = np.maximum(0.25, rate_heat - np.maximum(0.0, -drift))

        q_cool = air_ref * np.maximum(1.0, current - 285.0)
        rate_cool = 0.55 * gain * q_cool / (1.0 + gain * air_ref)
        net_cool = np.maximum(0.25, rate_cool - np.maximum(0.0, drift))

        steps_needed = int(max(float(np.ceil(deficit / net_heat).max()), float(np.ceil(excess / net_cool).max())))
        if steps_needed <= 0:
            return None
        trigger = steps_needed + (1 if steps_needed >= 2 else 0)
        if steps_left > trigger:
            return None
        if steps_left <= 1:
            return np.full_like(current, goal_low), np.full_like(current, goal_high), False

        frac = 1.0 / float(steps_left)
        step_low = np.where(idle >= goal_low, goal_low, np.minimum(goal_low, current + np.maximum(0.0, goal_low - current) * frac))
        step_high = np.where(idle <= goal_high, goal_high, np.maximum(goal_high, current - np.maximum(0.0, current - goal_high) * frac))
        return step_low, step_high, False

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

    def _eval_candidate(
        self,
        setpoint,
        recirc,
        peak_cap,
        outside,
        returning,
        idle,
        gain,
        lower,
        low,
        high,
        real_low,
        real_high,
        active_mask,
        comfort_kw,
        cold_pen,
    ):
        mixed = recirc * returning + (1.0 - recirc) * outside
        supply = min(setpoint, mixed)

        heat_req = np.maximum(0.0, (low - idle) / (gain * np.maximum(1.0, self.DISCHARGE - low)))
        cool_gap = high - supply
        cool_req = np.where(
            cool_gap > 1.0,
            np.maximum(0.0, (idle - high) / (gain * np.maximum(1.0, cool_gap))),
            0.0,
        )
        flow = np.minimum(1.60, np.maximum(heat_req, cool_req) / self.AIR)
        peak = max(1.0, float(flow.max()))
        if peak_cap is not None:
            peak = min(peak, peak_cap)
        damper = np.clip(flow / peak, 0.10, 1.0)
        air = self.AIR * peak * damper

        vol_flow = float(np.sum(air)) / (1.2 * 1.006)
        if vol_flow > self.MAX_FLOW_M3_S:
            air = air * (self.MAX_FLOW_M3_S / vol_flow)

        max_reheat = air * np.maximum(0.0, self.DISCHARGE - supply)
        reheat_need = np.clip(lower - air * (supply - low), 0.0, max_reheat)
        cap_w = self.WATER * max(1.0, 350.0 - supply)
        valve = np.minimum(1.0, reheat_need / cap_w)
        reheat = np.minimum(cap_w * valve, max_reheat)

        intercept = air * supply + reheat

        sum_air = float(np.sum(air))
        p_fan = self.FAN_COEFF * (2.0 - recirc) * (peak ** 2) * sum_air
        p_chill = sum_air * max(0.0, mixed - supply) / self.COOL_COP
        c_gas = self.GAS_WEIGHT * float(np.sum(reheat))
        if cold_pen > 0.0 and float(valve.max()) > 1e-6:
            c_gas += cold_pen

        c_comf = 0.0
        if comfort_kw > 0.0 and np.any(active_mask):
            sup_hi = min(setpoint, recirc * (returning + 0.30) + (1.0 - recirc) * outside)
            sup_lo = min(setpoint, recirc * (returning - 0.30) + (1.0 - recirc) * outside)
            tn_hi = (idle + gain * (air * sup_hi + reheat)) / (1.0 + gain * air)
            tn_lo = (idle + gain * (air * sup_lo + reheat)) / (1.0 + gain * air)
            am = active_mask
            v_real = np.maximum(0.0, np.maximum(real_low - tn_lo[am], tn_hi[am] - real_high))
            v_buf = np.maximum(0.0, np.maximum(low[am] - tn_lo[am], tn_hi[am] - high[am]))
            c_comf = comfort_kw * (
                10.0 * float(np.sum(v_real))
                + 40.0 * float(np.sum(v_real ** 2))
                + 2.5 * float(np.sum(v_buf))
            )

        score = p_fan + p_chill + c_gas + c_comf
        return score, (setpoint, recirc, peak, damper, air, intercept, valve)

    def _can_ahu_off(self, sl, current, idle, real_low, real_high, active_mask):
        if not self.ahu_off_gate:
            return False
        if self.ctx_soon and not self.ctx_now:
            return False
        if not np.any(active_mask):
            return True
        if not (self.ctx_now and not self.ctx_empty and not self.ctx_eod_off and self.day_steps > 6):
            return False
        u = np.clip(self.err_ema[sl][active_mask], 0.025, 0.11)
        base_m = 0.035 if not self.ctx_soon else self.off_margin
        margin = np.maximum(base_m, 1.10 * u)
        cur = current[active_mask]
        idl = idle[active_mask]
        last_d = np.abs(self.response.last_delta[sl][active_mask])
        return bool(
            np.all(cur >= real_low + 0.03)
            and np.all(cur <= real_high - 0.03)
            and np.all(idl >= real_low + margin)
            and np.all(idl <= real_high - margin)
            and np.max(last_d) <= 0.18
        )

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        if id(unit) not in self.by_ahu:
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        sl, w_area = self.by_ahu[id(unit)]
        gain = self.response.gain[sl]
        idle = low - gain * lower
        real_low, real_high = self.baseline.comfort
        vacant = self.ctx_vacant[sl] if self.ctx_vacant is not None else np.zeros_like(gain, dtype=bool)
        in_service = (self.ctx_now and not self.ctx_empty and not self.ctx_eod_off) or (
            self.ctx_soon and not self.ctx_now
        )
        active_mask = (~vacant) if in_service else np.zeros_like(gain, dtype=bool)

        if (not flush_only) and self._can_ahu_off(sl, current, idle, real_low, real_high, active_mask):
            zero = np.zeros_like(current)
            return zero, zero, zero

        if not self.econ_dispatch:
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        returning = float(np.dot(w_area, current))
        if flush_only:
            # Pure free-economizer morning flush: SAT=305 K (chiller OFF), recirc=0.0, peak=1.0!
            supply = min(305.0, outside)
            cool_gap = np.maximum(1.0, np.minimum(current, high) - supply)
            cool_req = np.maximum(0.0, (idle - high) / (gain * cool_gap))
            damper = np.clip(cool_req / self.AIR, 0.10, 1.0)
            air = self.AIR * damper
            discrete[unit["run"]] = 1
            continuous[unit["pressure"]] = -0.8  # exact 200 Pa (peak = 1.0)
            continuous[unit["supply"]] = 1.0  # 305 K -> chiller OFF
            continuous[unit["recirc"]] = -1.0  # 0.0 -> 100% free outside air
            for zone, opening in zip(unit["zones"], damper):
                continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
            return air, air * supply, np.zeros_like(current)

        comfort_kw = (
            self.COMFORT_RATIO * self.n_ahus / max(1, self.n_zones)
            if (self.ctx_now and not self.ctx_empty and not self.ctx_eod_off)
            else 0.0
        )
        cold_pen = (
            self.cold_boiler_penalty
            if (
                self.smart_boiler
                and self.instant_boiler is not True
                and outside > 278.0
                and math.isfinite(self.ctx_tank)
                and self.ctx_tank < 342.0
            )
            else 0.0
        )

        pairs = [(305.0, 0.70)]
        mixed_70 = 0.70 * returning + 0.30 * outside
        want_cool = bool(
            demand.min() < -0.02
            or (in_service and np.any(idle[active_mask] > high[active_mask] - 0.05))
        )
        want_heat = bool(demand.max() > 0.05)

        if want_cool:
            for sat in self.SAT_GRID:
                if sat < mixed_70 - 0.05:
                    pairs.append((sat, 0.70))
            allow_econ = (outside < returning - 0.65) and (
                outside > 282.0 or (not want_heat and float(idle.min()) > real_low + 0.6)
            )
            if allow_econ:
                denom = returning - outside
                seen_r = {0.70}
                for rec in self.ECON_RECIRCS:
                    if rec not in seen_r:
                        seen_r.add(rec)
                        pairs.append((305.0, rec))
                for tgt in self.ECON_TARGETS:
                    r_free = float(np.clip((tgt - outside) / denom, 0.0, 0.70))
                    r_key = round(r_free, 3)
                    if r_key not in seen_r:
                        seen_r.add(r_key)
                        pairs.append((305.0, r_free))
                    if tgt < outside - 0.05:
                        pairs.append((tgt, 0.0))
        if want_heat and outside > returning + 0.65:
            pairs.append((305.0, 0.0))

        force_peak_1 = bool(self.pre_ramp and (not self.ctx_now) and self.ctx_soon and self.pre_steps < 12)

        best_score = math.inf
        best_cand = None
        for sat, rec in pairs:
            cap0 = 1.0 if force_peak_1 else None
            sc, cand = self._eval_candidate(
                sat, rec, cap0, outside, returning, idle, gain, lower, low, high,
                real_low, real_high, active_mask, comfort_kw, cold_pen,
            )
            if sc < best_score:
                best_score, best_cand = sc, cand
            if self.pressure_trim and cap0 is None and cand[2] > 1.02:
                sc_trim, cand_trim = self._eval_candidate(
                    sat, rec, 1.0, outside, returning, idle, gain, lower, low, high,
                    real_low, real_high, active_mask, comfort_kw, cold_pen,
                )
                if sc_trim < best_score:
                    best_score, best_cand = sc_trim, cand_trim

        setpoint, recirc, peak, damper, air, intercept, valve = best_cand
        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((setpoint - 295.0) / 10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        return air, intercept, valve

    def _water_supply_command(self, baseline, peak, outdoor, temperature, tank):
        if peak > 0.0:
            return 1.0
        if not self.smart_boiler:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        if self.instant_boiler is True:
            return -1.0
        real_low = baseline.comfort[0]
        min_out = float(min(outdoor))
        min_temp = float(temperature.min())
        service_window = (self.ctx_now and not self.ctx_empty and not self.ctx_eod_off) or self.ctx_soon
        if service_window and (self.heated_steps_ago <= 24 or min_temp < real_low + 0.30 or min_out < 276.0):
            return 1.0
        winter_hold = min_out < 276.0 or (
            min_out < 283.0 and (max(self.heated_steps_day, self.heated_yesterday) >= 12 or self.heated_steps_ago <= 288)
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

        field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, field) if field is not None else math.nan
        self.ctx_tank = tank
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

        self.ctx_hod = self._decode_hod(baseline, obs)
        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = ZoneResponse(temperature, self.initial_gain(baseline, zones))
        current, idle = self.response.predict(temperature)
        if self.err_ema is not None and len(self.err_ema) == len(temperature):
            err_k = np.abs(self.response.innovation * self.response.gain)
            self.err_ema = 0.85 * self.err_ema + 0.15 * np.clip(err_k, 0.0, 0.5)

        now_b = readings[0] >= 0.5
        soon_b = readings[1] >= 0.5
        low, high = self.targets(baseline, now_b, soon_b, readings[2])

        # Wall-loss-checked pre-noon TOU cooling shift (11:15-11:55 before 12:00 18c->20c jump)
        # Only triggers when ambient is hot enough (outside >= 306 K, e.g. Phoenix) that 10% TOU
        # saving beats the ~5% extra wall heat gain over 30-45 min (skipped in mild Singapore!).
        if (
            self.econ_dispatch
            and now_b
            and soon_b
            and not self.ctx_empty
            and math.isfinite(self.ctx_hod)
            and 11.25 <= self.ctx_hod < 12.0
            and float(min(outdoor)) >= 306.0
        ):
            vacant = self.ctx_vacant if self.ctx_vacant is not None else np.zeros_like(low, dtype=bool)
            high = np.where(~vacant, np.maximum(baseline.comfort[0] + 1.4, high - 0.65), high)

        continuous, discrete = baseline._make_idle_actions()
        air = np.zeros_like(temperature)
        intercept = np.zeros_like(temperature)
        valves = np.zeros_like(temperature)
        start = 0
        for unit, outside in zip(baseline.ahus, outdoor):
            stop = start + len(unit["zones"])
            group = slice(start, stop)
            start = stop
            u_low, u_high = low[group], high[group]
            flush_only = False
            if self.pre_ramp and soon_b and not now_b:
                rec = self._pre_recovery_targets(outside, current[group], idle[group], group, baseline)
                if rec is None:
                    continue
                u_low, u_high, flush_only = rec
            u_lower = (u_low - idle[group]) / self.response.gain[group]
            u_upper = (u_high - idle[group]) / self.response.gain[group]
            u_demand = np.clip(np.zeros_like(u_lower), u_lower, u_upper)
            if (not flush_only) and float(np.max(np.abs(u_demand))) < 0.06:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit,
                outside,
                current[group],
                u_demand,
                u_lower,
                u_low,
                u_high,
                continuous,
                discrete,
                flush_only=flush_only,
            )

        peak = float(valves.max())
        if peak > 0.0:
            self.heated_steps_ago = 0
            self.ever_heated = True
            if now_b:
                self.heated_steps_day += 1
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
        if self.heat_feedback and self.response is not None and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self.normalized_flow(continuous, indices, baseline.water_pressure)
        return {"continuous_action": continuous, "discrete_action": discrete}
