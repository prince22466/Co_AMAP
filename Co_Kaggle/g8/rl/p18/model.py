"""Fast vectorized multi-mode receding-horizon MPC with TOU/carbon shifting and honest boiler control."""

import math

import numpy as np

from ..p10.model import PredictiveActor, ZoneResponse


class MpcDepartures:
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


class MpcActor(PredictiveActor):
    """Vectorized receding-horizon MPC over heating, cooling, mixed, free-economizer, and coast modes.

    Fixes & upgrades over initial draft:
    - Masks vacant zones out of extreme-temp fallback and heat/cool pulses (never conditions empty rooms).
    - Adds zero-chiller free economizer candidate (SAT=305 K, recirc < 0.70) and deeper drift-aware
      batch-heating pulses (0.55, 1.15, 1.85 K) over H=10 steps.
    - Gates pre-noon TOU cooling shift on outside >= 305.5 K so mild Singapore never overcools into
      higher exterior wall heat gain.
    - Adds 1/2/3-occupant vacancy inference, EOD 18:55 free shutoff, and online instantaneous-vs.-
      lagged boiler detection (100% honest 350 K whenever water_run == 1).
    """

    WEEKDAY_PRICE = np.array([
        16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
        16.0, 16.0, 16.0, 16.0, 16.0,
    ], dtype=float)
    WEEKEND_PRICE = np.full(24, 16.0, dtype=float)
    GRID_CARBON = np.array([
        88.1967, 87.7919, 87.8761, 87.8305, 88.0028, 88.1965,
        89.7066, 93.9795, 98.8587, 100.7854, 101.3867, 101.7796,
        102.5919, 103.4404, 104.1380, 104.7359, 102.0714, 97.0423,
        93.5790, 92.4636, 91.7291, 90.6921, 89.7655, 88.9995,
    ], dtype=float)

    GAS_PRICE_USD_KWH = 7.50 / 293.07107
    GAS_CARBON_KG_KWH = 53.12 / 293.07107

    AIR_RHO_CP = 1.2 * 1.006
    COOL_COP = 3.5
    FAN_EFF = 0.9
    MAX_FLOW_M3_S = 18.5
    SAT_CANDIDATES = (287.0, 289.0, 291.0, 293.0, 296.0, 305.0)
    HEAT_PULSES = (0.55, 1.15, 1.85)
    COOL_PULSES = (0.45, 0.90)

    def __init__(
        self,
        parent,
        *,
        horizon=10,
        mpc_enabled=True,
        coast_enabled=True,
        sat_search=True,
        pulse_enabled=True,
        tou_enabled=True,
        standby_enabled=True,
        heat_feedback=True,
        adaptive_occ=True,
        base_margin=0.02,
        sigma_mult=1.0,
        terminal_discount=0.97,
        comfort_risk_mult=1.10,
        max_step0_dev=0.14,
        min_gain_frac=0.002,
    ):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.mpc_enabled = mpc_enabled
        self.coast_enabled = coast_enabled
        self.sat_search = sat_search
        self.pulse_enabled = pulse_enabled
        self.tou_enabled = tou_enabled
        self.standby_enabled = standby_enabled
        self.heat_feedback = heat_feedback
        self.adaptive_occ = adaptive_occ
        self.base_margin = float(base_margin)
        self.sigma_mult = float(sigma_mult)
        self.terminal_discount = float(terminal_discount)
        self.comfort_risk_mult = float(comfort_risk_mult)
        self.max_step0_dev = float(max_step0_dev)
        self.min_gain_frac = float(min_gain_frac)
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.areas = {}
        self.sigma = None
        self.last_predicted = None
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.boiler_armed = False
        self.heated_steps_ago = 10**6
        self.ever_heated = False
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.last_occ_now = False
        self.last_occ_soon = False
        self.last_empty = False
        self.last_eod_off = False
        self.last_people = math.nan
        self.last_hod = math.nan
        self.last_weekday = True
        self.total_zones = 1
        self.num_ahus = 1
        self.decisions = {}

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
        self.slices = {}
        self.areas = {}
        areas = self._room_areas(baseline, zones)
        start = 0
        for unit in baseline.ahus:
            stop = start + len(unit["zones"])
            sl = slice(start, stop)
            self.slices[id(unit)] = sl
            if areas is not None:
                w = areas[sl]
                self.areas[id(unit)] = w / w.sum()
            else:
                self.areas[id(unit)] = np.full(stop - start, 1.0 / max(1, stop - start))
            start = stop
        self.total_zones = max(1, len(zones))
        self.num_ahus = max(1, len(baseline.ahus))
        if areas is not None:
            return np.clip(46.0 / (0.04 * areas + 8.0), 0.12, 1.3)
        return np.full(len(zones), 0.39)

    def _inferred_room_cap(self):
        if not self.adaptive_occ or self.total_zones <= 0:
            return 2
        if 0.65 * self.total_zones <= self.peak_people <= self.total_zones + 0.5:
            return 1
        if self.total_zones + 0.5 < self.peak_people <= 2.0 * self.total_zones + 0.5:
            return 2
        if 2.0 * self.total_zones + 0.5 < self.peak_people <= 3.0 * self.total_zones + 0.5:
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

    @staticmethod
    def _decode_time(baseline, obs):
        fields = baseline.fields
        hc = baseline._value(obs, fields.get("hod_cos_000"))
        hs = baseline._value(obs, fields.get("hod_sin_000"))
        hod = math.nan
        if math.isfinite(hc) and math.isfinite(hs) and (hc * hc + hs * hs) > 0.25:
            rad = math.atan2(hs, hc) % (2.0 * math.pi)
            hod = rad * (24.0 / (2.0 * math.pi))
        dc = baseline._value(obs, fields.get("dow_cos_000"))
        ds = baseline._value(obs, fields.get("dow_sin_000"))
        weekday = True
        if math.isfinite(dc) and math.isfinite(ds) and (dc * dc + ds * ds) > 0.25:
            rad = math.atan2(ds, dc) % (2.0 * math.pi)
            dow = int(round(rad * (7.0 / (2.0 * math.pi)))) % 7
            weekday = dow < 5
        return hod, weekday

    def _elec_gas_weights(self, hours_int, weekday):
        if self.tou_enabled and hours_int is not None:
            prices = (self.WEEKDAY_PRICE if weekday else self.WEEKEND_PRICE)[hours_int] / 100.0
            carbon = self.GRID_CARBON[hours_int] / 1000.0
        else:
            n = len(hours_int) if hours_int is not None else 1
            prices = np.full(n, 0.18, dtype=float)
            carbon = np.full(n, 0.096, dtype=float)
        pg = self.GAS_PRICE_USD_KWH
        cg = self.GAS_CARBON_KG_KWH
        k = float(self.num_ahus)
        d_cost = k * (80.0 * prices + 205.0 * pg)
        d_carb = k * (80.0 * carbon + 205.0 * cg)
        w_elec = 0.2 * prices / d_cost + 0.2 * carbon / d_carb
        w_gas = 0.2 * pg / d_cost + 0.2 * cg / d_carb
        return w_elec, w_gas

    def _step_weights(self, horizon, now, soon):
        h_idx = np.arange(horizon + 1, dtype=float)
        if self.tou_enabled and math.isfinite(self.last_hod):
            hours = ((self.last_hod + h_idx / 12.0) % 24.0).astype(int)
            w_elec, w_gas = self._elec_gas_weights(hours, self.last_weekday)
            fwd_hours = ((self.last_hod + np.array([1.0, 1.5, 2.0])) % 24.0).astype(int)
            fw_e, fw_g = self._elec_gas_weights(fwd_hours, self.last_weekday)
            term_elec = float(0.5 * w_elec[horizon] + 0.5 * fw_e.mean())
            term_gas = float(0.5 * w_gas[horizon] + 0.5 * fw_g.mean())
        else:
            w_elec, w_gas = self._elec_gas_weights(None, True)
            w_elec = np.full(horizon + 1, float(w_elec[0]), dtype=float)
            w_gas = np.full(horizon + 1, float(w_gas[0]), dtype=float)
            term_elec = float(w_elec[horizon])
            term_gas = float(w_gas[horizon])

        occ = np.ones(horizon + 1, dtype=bool)
        term_scale = 1.0
        if not now:
            if soon:
                rem_pre = max(0, 12 - self.pre_steps - 1)
                if rem_pre > 0:
                    occ[:min(rem_pre, horizon + 1)] = False
            else:
                occ[:] = False
                term_scale = 0.0
        elif not soon:
            rem_occ = max(0, 12 - self.end_steps)
            if math.isfinite(self.last_hod):
                eve = float(getattr(self.baseline, "building_meta_data", {}).get("evening_start_hour", 19.0))
                rem_hod = int(round((eve - self.last_hod) * 12.0))
                if 0 <= rem_hod <= 14:
                    rem_occ = rem_hod
            active_steps = max(0, rem_occ - 1)
            if active_steps <= horizon:
                occ[active_steps:] = False
                term_scale = 0.0
            else:
                term_scale = min(1.0, (active_steps - horizon) / 6.0)
        return w_elec, w_gas, occ, term_elec, term_gas, term_scale

    @staticmethod
    def _normalized_flow(continuous, valve_indices, pressure_index):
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
            bands = super().targets(baseline, now, soon, people)
            self.end_steps = self.end_steps + 1 if (now and not soon) else 0
            self.last_occ_now = bool(now)
            self.last_occ_soon = bool(soon)
            self.last_empty = bool(
                people == 0 and ((self.day_steps > 6 and not self.arrived) or self.day_steps > 84)
            )
            self.last_eod_off = False
            self.last_people = float(people) if math.isfinite(people) else math.nan
            return bands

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
        cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), 3, 8))
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > cutoff and not self.arrived) or self.day_steps > 84)
        )
        eod_off = bool(self.end_steps >= 12)

        if now and not empty and not eod_off and self.day_steps >= 84:
            cap = self._inferred_room_cap()
            if self.departures is None or not isinstance(self.departures, MpcDepartures):
                self.departures = MpcDepartures(n_z, room_cap=cap)
            vacant = self.departures.update(
                people, self.response.innovation, self.response.stable, room_cap=cap
            )
        else:
            self.departures = None
            vacant = np.zeros(n_z, dtype=bool)

        self.last_occ_now = bool(now)
        self.last_occ_soon = bool(soon)
        self.last_empty = bool(empty)
        self.last_eod_off = eod_off
        self.last_people = float(people) if math.isfinite(people) else math.nan

        if (now and not empty and not eod_off) or self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2.0)
            return np.where(vacant, low - 4.0, low + margin), np.where(vacant, high + 4.0, high - margin)
        return np.full(n_z, low - 18.0, dtype=float), np.full(n_z, high + 20.0, dtype=float)

    @staticmethod
    def _advance(x, free, gain, air, intercept):
        temp = (free + gain * intercept) / (1.0 + gain * air)
        return temp, free + ZoneResponse.MEMORY * (temp - x)

    def _effective_occ_rooms(self):
        n_z = float(self.total_zones)
        cap = float(self._inferred_room_cap())
        if not self.last_occ_now:
            return min(n_z, max(4.0, 0.5 * n_z))
        if math.isfinite(self.last_people) and self.last_people > 0.0:
            return float(np.clip(self.last_people / max(1.0, 0.9 * cap), 1.0, n_z))
        return max(1.0, 0.5 * n_z)

    def _build_candidates(
        self, outside, returning, current, idle, gain, low, high, real_low, real_high, demand, lower, vacant
    ):
        n_z = len(current)
        active = ~vacant
        p10_runs = float(np.max(np.abs(demand))) >= 0.06

        # Candidate 0: Exact P10 baseline action
        recirc0, sat0 = 0.70, 305.0
        if demand.min() < -0.04 and demand.max() < 0.15:
            sat0 = 285.0
            if outside < returning - 1.0:
                recirc0 = float(np.clip((sat0 - outside) / (returning - outside), 0.0, 0.70))
        if p10_runs:
            sup0 = min(sat0, recirc0 * returning + (1.0 - recirc0) * outside)
            heat0 = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
            cool0 = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(current, high) - sup0)
            flow0 = np.minimum(1.60, np.maximum(heat0, cool0) / self.AIR)
            peak0 = max(1.0, float(flow0.max()))
            damp0 = np.maximum(0.10, flow0 / peak0)
            air0 = self.AIR * peak0 * damp0
            reh0 = np.clip(lower - air0 * (sup0 - low), 0.0, air0 * (self.DISCHARGE - sup0))
            valve0 = np.minimum(1.0, reh0 / (self.WATER * (350.0 - sup0)))
        else:
            peak0 = 1.0
            damp0 = np.full(n_z, 0.10, dtype=float)
            air0 = np.zeros(n_z, dtype=float)
            valve0 = np.zeros(n_z, dtype=float)

        runs = [p10_runs]
        sats = [sat0]
        recircs = [recirc0]
        peaks = [peak0]
        dampers = [damp0]
        airs = [air0]
        valves = [valve0]
        labels = ["p10"]

        # Candidate 1: AHU OFF (Coast)
        if self.coast_enabled and p10_runs:
            zero = np.zeros(n_z, dtype=float)
            runs.append(False)
            sats.append(305.0)
            recircs.append(0.70)
            peaks.append(1.0)
            dampers.append(np.full(n_z, 0.10, dtype=float))
            airs.append(zero)
            valves.append(zero)
            labels.append("coast_off")

        has_cool = bool(demand.min() < -0.02)
        has_heat = bool(demand.max() > 0.02)

        # Candidate 2: Edge-of-band trim
        if p10_runs:
            e_lo = np.where(vacant, low, real_low + 0.02)
            e_hi = np.where(vacant, high, real_high - 0.02)
            e_low = (e_lo - idle) / gain
            e_upp = (e_hi - idle) / gain
            e_dem = np.clip(0.0, e_low, e_upp)
            if float(np.max(np.abs(e_dem))) >= 0.02:
                sup_e = min(sat0, recirc0 * returning + (1.0 - recirc0) * outside)
                hf = np.maximum(0.0, e_dem) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, e_lo))
                cf = np.where(
                    (e_dem < 0.0) & (e_hi - sup_e > 0.5),
                    np.maximum(0.0, idle - e_hi) / np.maximum(1e-6, gain * np.maximum(0.5, e_hi - sup_e)),
                    0.0,
                )
                fl = np.minimum(1.60, np.maximum(hf, cf) / self.AIR)
                pk = max(1.0, float(fl.max()))
                dm = np.maximum(0.10, fl / pk)
                ar = self.AIR * pk * dm
                rh = np.clip(e_low - ar * (sup_e - e_lo), 0.0, ar * (self.DISCHARGE - sup_e))
                vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_e)))
                runs.append(True)
                sats.append(sat0)
                recircs.append(recirc0)
                peaks.append(pk)
                dampers.append(dm)
                airs.append(ar)
                valves.append(vl)
                labels.append("edge_trim")

        # Candidate 3: Zero-chiller free economizer (SAT=305 K, recirc=0.0) when ambient < return
        if self.sat_search and has_cool and (not has_heat) and outside < returning - 0.70 and outside < real_high - 1.5:
            for rec_f in (0.0, float(np.clip((289.0 - outside) / max(0.5, returning - outside), 0.0, 0.70))):
                sup_f = min(305.0, rec_f * returning + (1.0 - rec_f) * outside)
                tgt_hi = np.where(vacant, high, real_high - 0.04)
                cool_denom = tgt_hi - sup_f
                cf = np.where(
                    (demand < 0.0) & (cool_denom > 0.5),
                    np.maximum(0.0, idle - tgt_hi) / np.maximum(1e-6, gain * np.maximum(0.5, cool_denom)),
                    0.0,
                )
                fl = np.minimum(1.60, cf / self.AIR)
                pk = max(1.0, float(fl.max()))
                dm = np.maximum(0.10, fl / pk)
                ar = self.AIR * pk * dm
                rh = np.clip(lower - ar * (sup_f - low), 0.0, ar * (self.DISCHARGE - sup_f))
                vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_f)))
                runs.append(True)
                sats.append(305.0)
                recircs.append(rec_f)
                peaks.append(pk)
                dampers.append(dm)
                airs.append(ar)
                valves.append(vl)
                labels.append(f"free_econ_{rec_f:.2f}")

        # Candidates 4..k: Warmer cooling SATs & mixed-load SAT search
        if self.sat_search and has_cool:
            raw_sats = self.SAT_CANDIDATES if not has_heat else (285.0, *self.SAT_CANDIDATES)
            sat_arr = np.array([s for s in raw_sats if not (p10_runs and abs(s - sat0) < 0.2)], dtype=float)
            if len(sat_arr):
                if (not has_heat) and outside < returning - 0.5:
                    rec_arr = np.where(
                        sat_arr <= 304.0,
                        np.clip((sat_arr - outside) / max(0.5, returning - outside), 0.0, 0.70),
                        0.70,
                    )
                else:
                    rec_arr = np.full_like(sat_arr, 0.70)
                mix_arr = rec_arr * returning + (1.0 - rec_arr) * outside
                sup_arr = np.minimum(sat_arr, mix_arr)[:, None]
                tgt_hi = np.where(vacant, high, real_high - 0.05)
                heat_f = (np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low)))[None, :]
                cool_denom = tgt_hi[None, :] - sup_arr
                cool_f = np.where(
                    (demand[None, :] < 0.0) & (cool_denom > 0.5),
                    np.maximum(0.0, idle[None, :] - tgt_hi[None, :]) / np.maximum(1e-6, gain[None, :] * np.maximum(0.5, cool_denom)),
                    0.0,
                )
                flow_arr = np.minimum(1.60, np.maximum(heat_f, cool_f) / self.AIR)
                pk_arr = np.maximum(1.0, flow_arr.max(axis=1))
                dmp_arr = np.maximum(0.10, flow_arr / pk_arr[:, None])
                air_arr = self.AIR * pk_arr[:, None] * dmp_arr
                reh_arr = np.clip(lower[None, :] - air_arr * (sup_arr - low[None, :]), 0.0, air_arr * (self.DISCHARGE - sup_arr))
                vlv_arr = np.minimum(1.0, reh_arr / (self.WATER * np.maximum(1.0, 350.0 - sup_arr)))
                for i, s in enumerate(sat_arr):
                    runs.append(True)
                    sats.append(float(s))
                    recircs.append(float(rec_arr[i]))
                    peaks.append(float(pk_arr[i]))
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(f"sat_{int(s)}")

        # Candidates k+1..m: Peak=1.0 synchronized batch-heating & pre-cooling pulses (ACTIVE ZONES ONLY!)
        if self.pulse_enabled and self.last_occ_now and not self.last_empty and not self.last_eod_off and np.any(active):
            if has_heat and outside < real_low + 2.0 and self.end_steps < 8:
                depths = np.asarray(self.HEAT_PULSES, dtype=float)[:, None]
                sat_p, rec_p = 305.0, 0.70
                sup_p = min(sat_p, rec_p * returning + (1.0 - rec_p) * outside)
                # Only pulse active zones (leave vacant zones untouched at low!)
                raw_tgt = np.minimum(real_low + depths, real_high - 0.30)
                target = np.where(active[None, :], raw_tgt, low[None, :])
                target_lower = (target - idle[None, :]) / gain[None, :]
                need_kw = np.maximum(0.0, target_lower)
                dmp_arr = np.clip(need_kw / (self.AIR * np.maximum(1.0, self.DISCHARGE - target)), 0.10, 1.0)
                air_arr = self.AIR * dmp_arr
                reh_arr = np.clip(target_lower - air_arr * (sup_p - target), 0.0, air_arr * (self.DISCHARGE - sup_p))
                vlv_arr = np.minimum(1.0, reh_arr / (self.WATER * max(1.0, 350.0 - sup_p)))
                for i, d in enumerate(self.HEAT_PULSES):
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(f"pulse_heat_{d:.2f}")
            pre_noon_hot = (
                self.tou_enabled
                and math.isfinite(self.last_hod)
                and 10.75 <= self.last_hod < 12.0
                and outside >= 305.5
                and np.any(idle[active] > real_high - 0.55)
            )
            if has_cool or pre_noon_hot:
                depths = np.asarray(self.COOL_PULSES, dtype=float)[:, None]
                sat_p = 285.0
                rec_p = (
                    float(np.clip((sat_p - outside) / max(0.5, returning - outside), 0.0, 0.70))
                    if (not has_heat and outside < returning - 0.5)
                    else 0.70
                )
                sup_p = min(sat_p, rec_p * returning + (1.0 - rec_p) * outside)
                raw_tgt = np.maximum(real_high - depths, real_low + 0.35)
                target = np.where(active[None, :], raw_tgt, high[None, :])
                cool_denom = np.maximum(0.5, target - sup_p)
                req_air = np.where(
                    idle[None, :] > target,
                    (idle[None, :] - target) / np.maximum(1e-6, gain[None, :] * cool_denom),
                    0.0,
                )
                dmp_arr = np.clip(req_air / self.AIR, 0.10, 1.0)
                air_arr = self.AIR * dmp_arr
                floor_t = np.where(active, real_low + 0.06, low)
                lower_floor = ((floor_t - idle) / gain)[None, :]
                reh_arr = np.clip(lower_floor - air_arr * (sup_p - floor_t[None, :]), 0.0, air_arr * (self.DISCHARGE - sup_p))
                vlv_arr = np.minimum(1.0, reh_arr / (self.WATER * max(1.0, 350.0 - sup_p)))
                for i, d in enumerate(self.COOL_PULSES):
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(f"pulse_cool_{d:.2f}")

        return (
            np.array(runs, dtype=bool),
            np.array(sats, dtype=float),
            np.array(recircs, dtype=float),
            np.array(peaks, dtype=float),
            dampers,
            np.vstack(airs),
            np.vstack(valves),
            labels,
        )

    def _rollout_score(
        self,
        run0, sat0, recirc0, peak0, air0, valve0,
        outside,
        weights_area,
        current,
        idle,
        gain,
        real_low,
        real_high,
        inner_low,
        inner_high,
        safe_margin,
        vacant,
        w_elec,
        w_gas,
        occ,
        term_elec,
        term_gas,
        term_scale,
    ):
        n_cand = len(run0)
        n_z = len(current)
        n_rows = 2 * n_cand
        ret_off = np.tile(np.array([-0.25, 0.25]), n_cand)
        drift_off = np.tile(np.array([-0.02, 0.02]), n_cand)[:, None]

        run_s = np.repeat(run0, 2)
        sat_s = np.repeat(sat0, 2)
        recirc_s = np.repeat(recirc0, 2)
        peak_s = np.repeat(peak0, 2)
        air_s = np.repeat(air0, 2, axis=0)
        valve_s = np.repeat(valve0, 2, axis=0)

        x = np.broadcast_to(current, (n_rows, n_z)).copy()
        free = np.broadcast_to(idle, (n_rows, n_z)).copy()
        g = gain[None, :]
        inv_g = 1.0 / g
        inv_air = 1.0 / self.AIR
        w_a = weights_area
        any_vacant = bool(np.any(vacant))
        occ_mask = (~vacant).astype(float)[None, :] if any_vacant else None

        safe_lo = np.where(vacant, real_low - 4.0, real_low + safe_margin)[None, :]
        safe_hi = np.where(vacant, real_high + 4.0, real_high - safe_margin)[None, :]
        score_lo = np.where(vacant, real_low - 4.0, real_low)[None, :]
        score_hi = np.where(vacant, real_high + 4.0, real_high)[None, :]
        in_lo = inner_low[None, :]
        in_hi = inner_high[None, :]

        n_occ_rooms = self._effective_occ_rooms()
        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)
        max_air_kw_k = self.MAX_FLOW_M3_S * self.AIR_RHO_CP
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

        total_cost = np.zeros(n_rows, dtype=float)
        valid = np.ones(n_rows, dtype=bool)
        first_true_dev = np.zeros(n_rows, dtype=float)

        for h in range(self.horizon):
            if h > 0:
                if not occ[h]:
                    x_next = free
                    free_next = free + ZoneResponse.MEMORY * (x_next - x)
                    x, free = x_next, free_next
                    continue
                lower_h = (in_lo - free) * inv_g
                upper_h = (in_hi - free) * inv_g
                dem_h = np.clip(0.0, lower_h, upper_h)
                if self.coast_enabled:
                    can_coast = np.all(free >= safe_lo, axis=1) & np.all(free <= safe_hi, axis=1)
                    run_s = (~can_coast) & (np.max(np.abs(dem_h), axis=1) >= 0.06)
                else:
                    run_s = np.max(np.abs(dem_h), axis=1) >= 0.06

                if not np.any(run_s):
                    x_next = free
                    free_next = free + ZoneResponse.MEMORY * (x_next - x)
                    dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                    if any_vacant:
                        dev *= occ_mask
                    total_cost += w_comf * dev.sum(axis=1)
                    x, free = x_next, free_next
                    continue

                ret_h = x @ w_a
                cool_mode = (dem_h.min(axis=1) < -0.04) & (dem_h.max(axis=1) < 0.15)
                sat_s = np.where(cool_mode, 285.0, 305.0)
                econ = cool_mode & (outside < ret_h - 1.0)
                recirc_s = np.where(
                    econ,
                    np.clip((285.0 - outside) / np.maximum(0.5, ret_h - outside), 0.0, 0.70),
                    0.70,
                )
                mix_h = recirc_s * ret_h + (1.0 - recirc_s) * outside
                sup_h = np.minimum(sat_s, mix_h)[:, None]

                heat_f = np.maximum(0.0, dem_h) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, in_lo))
                cool_f = np.maximum(0.0, -dem_h) / np.maximum(1.0, np.minimum(x, in_hi) - sup_h)
                flow_h = np.minimum(1.60, np.maximum(heat_f, cool_f) * inv_air)
                peak_s = np.maximum(1.0, flow_h.max(axis=1))
                air_s = (self.AIR * peak_s[:, None]) * np.maximum(0.10, flow_h / peak_s[:, None])
                air_s[~run_s] = 0.0

                reh_h = np.clip(lower_h - air_s * (sup_h - in_lo), 0.0, air_s * (self.DISCHARGE - sup_h))
                valve_s = np.minimum(1.0, reh_h / (self.WATER * np.maximum(1.0, 350.0 - sup_h)))
                valve_s[~run_s] = 0.0

            total_air = air_s.sum(axis=1)
            valid &= total_air <= max_air_kw_k

            ret_actual = (x @ w_a) + ret_off
            mixed = recirc_s * ret_actual + (1.0 - recirc_s) * outside
            supply = np.minimum(sat_s, mixed)
            supply_col = supply[:, None]

            any_valve = bool(np.any(valve_s > 1e-6))
            if any_valve:
                reheat_kw = np.minimum(
                    valve_s * (self.WATER * np.maximum(0.0, 350.0 - supply_col)),
                    air_s * np.maximum(0.0, self.DISCHARGE - supply_col),
                )
                reheat_kw[~run_s] = 0.0
                intercept = air_s * supply_col + reheat_kw
                gas_kw = reheat_kw.sum(axis=1)
                v_max = valve_s.max(axis=1)
                pump_kw = np.where(
                    v_max > 1e-6,
                    valve_s.sum(axis=1) * pump_coeff * (np.maximum(1e-3, v_max) ** 2),
                    0.0,
                )
            else:
                intercept = air_s * supply_col
                gas_kw = 0.0
                pump_kw = 0.0

            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, air_s, intercept)

            fan_kw = total_air * (fan_coeff * (peak_s ** 2) * (2.0 - recirc_s))
            chill_kw = total_air * (np.maximum(0.0, mixed - supply) / self.COOL_COP)
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw

            if occ[h]:
                dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                if any_vacant:
                    dev *= occ_mask
                shortfall = np.where(dev <= 5.0, dev, 5.0 + ((dev - 5.0) ** 2) * 0.2)
                step_loss += w_comf * shortfall.sum(axis=1)
                if h == 0:
                    first_true_dev = dev.max(axis=1)

            total_cost += step_loss
            x, free = x_next, free_next

        if term_scale > 0.0 and occ[self.horizon]:
            x_end = x.reshape(n_cand, 2, n_z)
            free_end = free.reshape(n_cand, 2, n_z)
            d_th = (x_end - x_end[0:1]) * inv_g[None, :, :]
            drift_end = free_end - x_end
            is_warm = (drift_end > 0.005) | ((outside > real_high - 1.5) & (drift_end >= -0.005))
            is_cold = (drift_end < -0.005) | ((outside < real_low - 1.5) & (drift_end <= 0.005))

            ret_nom = float(np.dot(weights_area, current))
            mix_nom = 0.70 * ret_nom + 0.30 * outside
            inv_eta_heat = max(1.0, (self.DISCHARGE - mix_nom) / max(1.0, self.DISCHARGE - real_low))
            inv_eta_cool = max(0.0, (mix_nom - 285.0) / max(1.0, real_high - 285.0))
            if outside < ret_nom - 1.0:
                mix_econ = min(mix_nom, max(285.0, outside))
                inv_eta_cool = max(0.0, (mix_econ - 285.0) / max(1.0, real_high - 285.0))

            c_cool = term_scale * (term_elec / self.COOL_COP) * inv_eta_cool
            c_heat = term_scale * term_gas * inv_eta_heat
            disc = self.terminal_discount
            cool_term = np.where(d_th >= 0.0, d_th * c_cool, d_th * (c_cool * disc))
            heat_term = np.where(d_th <= 0.0, (-d_th) * c_heat, (-d_th) * (c_heat * disc))
            term = np.where(is_warm, cool_term, np.where(is_cold, heat_term, 0.0))
            if any_vacant:
                term *= occ_mask[None, :, :]
            total_cost += term.sum(axis=2).reshape(n_rows)

        cost_mat = total_cost.reshape(n_cand, 2)
        valid_cand = valid.reshape(n_cand, 2).all(axis=1)
        worst_cost = np.max(cost_mat, axis=1)
        first_td = np.max(first_true_dev.reshape(n_cand, 2), axis=1)
        valid_cand &= first_td <= first_td[0] + self.max_step0_dev
        return np.where(valid_cand, worst_cost, np.inf)

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        sl = self.slices.get(id(unit))
        if not self.mpc_enabled or sl is None or not (self.last_occ_now or self.last_occ_soon):
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        real_low, real_high = self.baseline.comfort
        vacant = (low < real_low - 0.5) & (high > real_high + 0.5)
        active = ~vacant
        # Check extreme-temperature fallback ONLY on active zones (vacant rooms may drift > 2 K!).
        if real_high - real_low <= 0.4 or (
            np.any(active) and (np.any(current[active] < real_low - 2.0) or np.any(current[active] > real_high + 2.0))
        ):
            self.decisions["fallback_extreme"] = self.decisions.get("fallback_extreme", 0) + 1
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        gain = self.response.gain[sl]
        idle = low - gain * lower
        w_area = self.areas[id(unit)]
        returning = float(np.dot(w_area, current))

        sig = self.sigma[sl] if self.sigma is not None else np.full_like(current, 0.025)
        safe_margin = np.clip(self.base_margin + self.sigma_mult * sig, 0.015, 0.10)

        run0, sat0, recirc0, peak0, dampers, air0, valve0, labels = self._build_candidates(
            outside, returning, current, idle, gain, low, high, real_low, real_high, demand, lower, vacant
        )
        if len(run0) == 1:
            if not run0[0]:
                zero = np.zeros_like(current)
                return zero, zero, zero
            return super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        w_elec, w_gas, occ, term_elec, term_gas, term_scale = self._step_weights(
            self.horizon, self.last_occ_now, self.last_occ_soon
        )
        costs = self._rollout_score(
            run0, sat0, recirc0, peak0, air0, valve0,
            outside, w_area, current, idle, gain,
            real_low, real_high, low, high, safe_margin, vacant,
            w_elec, w_gas, occ, term_elec, term_gas, term_scale,
        )

        best_idx = int(np.argmin(costs))
        ref_cost = costs[0]
        best_cost = costs[best_idx]
        if best_idx != 0 and (not math.isfinite(best_cost) or best_cost >= ref_cost * (1.0 - self.min_gain_frac) - 1e-8):
            best_idx = 0

        label = labels[best_idx]
        self.decisions[label] = self.decisions.get(label, 0) + 1
        if not run0[best_idx]:
            zero = np.zeros_like(current)
            return zero, zero, zero

        sat = float(sat0[best_idx])
        recirc = float(recirc0[best_idx])
        peak = float(peak0[best_idx])
        damper = dampers[best_idx]
        air = air0[best_idx]
        valve = valve0[best_idx]

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((sat - 295.0) / 10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        supply = min(sat, recirc * returning + (1.0 - recirc) * outside)
        cap = self.WATER * max(0.0, 350.0 - supply)
        reheat = np.minimum(valve * cap, air * np.maximum(0.0, self.DISCHARGE - supply))
        return air, air * supply + reheat, valve

    def _water_supply_command(self, baseline, peak, outdoor, temperature, tank, now, soon):
        if peak > 0.0:
            self.boiler_armed = True
            return 1.0
        if not self.standby_enabled:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        if self.instant_boiler is True:
            return -1.0
        min_out = float(min(outdoor))
        min_temp = float(temperature.min())
        real_low = baseline.comfort[0]
        service = (now and not self.last_empty and not self.last_eod_off) or soon
        if min_out < 278.0 or (service and min_temp < real_low + 0.25):
            self.boiler_armed = True
        elif min_out >= 292.0 and min_temp >= real_low + 1.0:
            self.boiler_armed = False
        if not self.boiler_armed:
            return -1.0
        if service and (self.heated_steps_ago <= 24 or min_temp < real_low + 0.35 or min_out < 276.0):
            return 1.0
        if math.isfinite(tank) and 310.0 <= tank <= 350.0:
            return float(np.clip((tank - 330.0) / 20.0, -1.0, 1.0))
        return 1.0

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline

        field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, field) if field is not None else math.nan
        if self.standby_enabled:
            self._update_boiler_mode(tank)
        self.reconcile_pending_heat(baseline, tank)

        readings = [baseline._value(obs, baseline.fields.get(key))
                    for key in ("comfort_mode_now", "comfort_mode_soon", "num_occupants")]
        outdoor = []
        zones = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            if (not math.isfinite(outside) or not unit["zones"]
                    or any(unit.get(k) is None for k in ("pressure", "supply", "run", "recirc"))):
                break
            outdoor.append(outside)
            zones.extend(unit["zones"])
        states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
        if (not zones or len(outdoor) != len(baseline.ahus)
                or None in (baseline.water_run, baseline.water_supply, baseline.water_pressure)
                or any(z.get("damper") is None or z.get("valve") is None for z in zones)
                or not all(math.isfinite(v) for v in readings[:2])
                or any(s is None or not math.isfinite(s["temperature_k"]) for s in states)):
            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        self.last_hod, self.last_weekday = self._decode_time(baseline, obs)
        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = ZoneResponse(temperature, self.initial_gain(baseline, zones))
            self.sigma = np.full(len(zones), 0.025, dtype=float)
            self.last_predicted = temperature.copy()
        else:
            if self.last_predicted is not None:
                err = np.abs(temperature - self.last_predicted)
                self.sigma = 0.85 * self.sigma + 0.15 * np.clip(err, 0.0, 0.40)

        current, idle = self.response.predict(temperature)
        self.last_predicted = current.copy()

        now = readings[0] >= 0.5
        soon = readings[1] >= 0.5
        low, high = self.targets(baseline, now, soon, readings[2])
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
            pre_cool_check = (
                self.mpc_enabled and self.pulse_enabled and self.tou_enabled
                and now and soon and not self.last_empty
                and math.isfinite(self.last_hod)
                and 10.75 <= self.last_hod < 12.0
                and outside >= 305.5
                and np.any(idle[group] > baseline.comfort[1] - 0.55)
            )
            if np.max(np.abs(demand[group])) < 0.06 and not pre_cool_check:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit, outside, current[group], demand[group], lower[group], low[group], high[group],
                continuous, discrete,
            )

        peak = float(valves.max())
        if peak > 0.0:
            self.heated_steps_ago = 0
            self.ever_heated = True
            scale = max(1e-3 if self.standby_enabled else 0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = float(np.clip(2.0 * scale ** 2 - 1.0, -1.0, 1.0))
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        else:
            self.heated_steps_ago += 1

        ws_act = self._water_supply_command(baseline, peak, outdoor, temperature, tank, now, soon)
        continuous[baseline.water_supply] = ws_act
        self.last_tank_cmd = 330.0 + 20.0 * ws_act

        self.response.pending = (intercept, air)
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self._normalized_flow(continuous, indices, baseline.water_pressure)
        return {"continuous_action": continuous, "discrete_action": discrete}
