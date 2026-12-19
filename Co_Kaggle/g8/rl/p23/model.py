"""P23: Building-agnostic online-adaptive controller closing material-property and HVAC-system gaps."""

import math

import numpy as np

from ..p10.model import PredictiveActor, ZoneResponse


class AdaptiveMaterialZoneResponse(ZoneResponse):
    """Per-zone online 2-node air + thermal-slab + outdoor-UA thermal response estimator.

    Closes the material-property adaptation gap (training buildings vary 3x in exterior facade
    conductivity and 3.1x in interior thermal-slab density; hidden buildings may vary even more)
    using online identification:
    - gain (K/kW), thermal memory (AR lag), and disturbance-reactive 1-step error sigma.
    - Latent per-zone thermal slab node `slab_temp` (updated every step, including overnight)
      with online-adapted coupling `slab_coupling` (K/step per K of `slab_temp - T_air`).
    - Online per-zone envelope UA conductance `ua_env` (K/step per K of `T_out - T_air`)
      estimated via bounded normalized LMS on calm steps when `|T_out - T_air| > 3 K`.
    When `adaptive_materials=False`, reproduces P21 BalancedTailSafeZoneResponse bit-for-bit.
    """

    MEM_MIN = 0.30
    MEM_MAX = 0.78
    MEM_LR = 0.12
    SIGMA_INIT = 0.025
    SIGMA_ALPHA = 0.15
    SLAB_ALPHA = 0.022       # ~45-step (~3.75 h) slab thermal time constant
    SLAB_K_INIT = 0.035      # initial K/step coupling per K of (T_slab - T_air)
    SLAB_K_MAX = 0.14
    SLAB_K_LR = 0.035
    UA_INIT = 0.0015         # initial K/step per K of (T_out - T_air)
    UA_MAX = 0.020
    UA_LR = 0.025
    MAX_CORR_K = 0.65        # bound per-step residual correction for stability

    def __init__(self, temperature, gain, *, adapt_memory=True, tail_safe=True, adaptive_materials=True):
        super().__init__(temperature, gain)
        self.adapt_memory = adapt_memory
        self.tail_safe = tail_safe
        self.adaptive_materials = adaptive_materials
        self.memory = np.full_like(temperature, self.MEMORY, dtype=float)
        self.sigma = np.full_like(temperature, self.SIGMA_INIT, dtype=float)
        self.slab_temp = np.asarray(temperature, dtype=float).copy()
        self.slab_coupling = np.full_like(temperature, self.SLAB_K_INIT, dtype=float)
        self.ua_env = np.full_like(temperature, self.UA_INIT, dtype=float)
        self.slab_gap = np.zeros_like(temperature, dtype=float)
        self.prev_current = None
        self.last_outdoor = None
        self.steps = 0
        # Four per-zone hypotheses: AR only, slab only, envelope only, both.
        self.forecasts = None
        self.regret = np.zeros((4, len(temperature)), dtype=float)

    def _material_logits(self, temperature, skip_adapt):
        """Compare forecasts made before this sensor reading, in kelvin."""
        if self.forecasts is not None and not skip_adapt:
            error = np.abs(self.forecasts - temperature)
            # Discount old evidence and bound the influence of a single
            # unusual transition (e.g. occupants arriving or a door opening).
            self.regret *= 0.90
            self.regret += np.clip(error - error[:1], -0.05, 0.05)
        # One initial sigma of accumulated advantage gives odds of e:1.
        return (self.regret.min(axis=0) - self.regret) / self.SIGMA_INIT

    def _material_weights(self, temperature, skip_adapt):
        logits = self._material_logits(temperature, skip_adapt)
        weights = np.exp(logits)
        weights /= weights.sum(axis=0)
        return weights[1] + weights[3], weights[2] + weights[3]

    def predict(self, temperature, *, outdoor=None, skip_adapt=False):
        if self.prev_current is not None and not skip_adapt:
            err = np.abs(temperature - self.prev_current)
            clipped_err = np.minimum(0.40, err)
            if self.tail_safe:
                alpha = np.where(err > 1.0, 0.65, self.SIGMA_ALPHA)
                self.sigma += alpha * (clipped_err - self.sigma)
            else:
                self.sigma += self.SIGMA_ALPHA * (clipped_err - self.sigma)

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

        # Online 2-node thermal slab + outdoor envelope UA identification.
        env_corr = 0.0
        slab_corr = 0.0
        if self.adaptive_materials:
            slab_gap_now = self.slab_temp - temperature
            out_arr = None
            if outdoor is not None and len(outdoor) == len(temperature):
                out_arr = np.asarray(outdoor, dtype=float)
            elif self.last_outdoor is not None:
                out_arr = self.last_outdoor

            if self.steps >= 2 and not skip_adapt:
                calm = (np.abs(change) < 0.08) & (np.abs(delta) < 1.2)
                if np.any(calm):
                    base_pred = self.memory * self.last_delta + self.gain * change
                    residual = delta - base_pred
                    # Attribute residual smoothly to (T_slab - T_air) and (T_out - T_air).
                    if out_arr is not None:
                        d_out = out_arr - temperature
                        env_mask = calm & (np.abs(d_out) > 3.0)
                        if np.any(env_mask):
                            pred_env = self.ua_env * d_out + self.slab_coupling * slab_gap_now
                            grad_ua = (residual - pred_env) * d_out / (d_out * d_out + 25.0)
                            self.ua_env = np.where(
                                env_mask,
                                np.clip(self.ua_env + self.UA_LR * grad_ua, 0.0, self.UA_MAX),
                                self.ua_env,
                            )
                    slab_mask = calm & (np.abs(slab_gap_now) > 0.35)
                    if np.any(slab_mask):
                        pred_slab = self.slab_coupling * slab_gap_now + (
                            self.ua_env * (out_arr - temperature) if out_arr is not None else 0.0
                        )
                        grad_sk = (residual - pred_slab) * slab_gap_now / (slab_gap_now * slab_gap_now + 1.0)
                        self.slab_coupling = np.where(
                            slab_mask,
                            np.clip(self.slab_coupling + self.SLAB_K_LR * grad_sk, 0.0, self.SLAB_K_MAX),
                            self.slab_coupling,
                        )

            # Advance latent slab node toward measured zone air temperature.
            self.slab_temp += self.SLAB_ALPHA * (temperature - self.slab_temp)
            self.slab_gap = self.slab_temp - temperature
            if out_arr is not None:
                self.last_outdoor = out_arr.copy()
                # Only apply incremental UA + slab correction beyond the AR memory term on large gaps
                # (calm overnight/steady-state drift is already partly reflected in `delta`).
                env_pull = self.ua_env * (out_arr - temperature)
            else:
                env_pull = 0.0
            slab_pull = self.slab_coupling * self.slab_gap
            # Blend in strongly when air temperature jumps rapidly away from slab (morning recovery)
            # or when extreme outdoor delta pushes envelope loss.
            jump_scale = np.minimum(1.0, np.abs(delta) / 0.80)
            slab_corr = np.clip(slab_pull * (0.25 + 0.75 * jump_scale), -self.MAX_CORR_K, self.MAX_CORR_K)
            env_corr = np.clip(env_pull * 0.25, -0.25, 0.25)

        intercept, conductance = self.pending
        trend = self.memory * delta + self.gain * (intercept - conductance * temperature - power)
        if self.adaptive_materials:
            slab_w, env_w = self._material_weights(temperature, skip_adapt)
            scale = 1.0 + self.gain * conductance
            base = temperature + trend / scale
            self.forecasts = np.stack((
                base, base + slab_corr / scale, base + env_corr / scale,
                base + (slab_corr + env_corr) / scale,
            ))
            trend = trend + slab_w * slab_corr + env_w * env_corr
        current = temperature + trend / (1.0 + self.gain * conductance)
        pending_power = intercept - conductance * current
        step_move = current - temperature
        idle = current + self.memory * step_move - self.gain * pending_power
        if self.adaptive_materials:
            slab_gap_next = (self.slab_temp + self.SLAB_ALPHA * (current - self.slab_temp)) - current
            env_next = self.ua_env * (self.last_outdoor - current) if self.last_outdoor is not None else 0.0
            idle = idle + np.clip(
                0.5 * slab_w * self.slab_coupling * slab_gap_next + 0.25 * env_w * env_next,
                -self.MAX_CORR_K,
                self.MAX_CORR_K,
            )
            self.slab_gap = slab_gap_next
        self.last, self.last_delta, self.last_power = temperature, delta, power
        self.observed = self.pending
        self.prev_current = current.copy()
        self.steps += 1
        return current, idle


class HvacSystemId:
    """Online HVAC plant & duct parameter auto-identifier with safe physical defaults.

    Closes the HVAC-system adaptation gap on unseen buildings by identifying:
    - Boiler vs. Air-Source Heat Pump (ASHP) heat source (adjusts energy/carbon weights using
      temperature-dependent COP_ashp(T_out) when ASHP is detected from metadata/observations).
    - Actual boiler/tank heating & cooling slew rates (K/step) from measured tank transitions.
    - Per-AHU airflow ceiling (m³/s) when `supply_air_flowrate_sensor` is exposed.
    - Equipment running floors (`min_damper`, `min_pressure_pa`, `max_recirc`) from metadata if set.
    """

    DEFAULT_MAX_FLOW_M3_S = 18.5
    DEFAULT_EMERGENCY_MAX_FLOW_M3_S = 19.5
    DEFAULT_HEAT_RATE_K = 0.50
    DEFAULT_COOL_RATE_K = 0.10
    DEFAULT_ASHP_COP_REF = 3.2  # at 280 K (~7 C) outdoor temperature

    def __init__(self, metadata=None, field_names=None, num_ahus=1):
        meta = metadata if isinstance(metadata, dict) else {}

        def bounded(key, default, lo, hi):
            try:
                value = float(meta.get(key, default))
            except (TypeError, ValueError, OverflowError):
                return default
            return min(hi, max(lo, value)) if math.isfinite(value) else default

        def mentions_pump(value):
            name = str(value).lower().replace("-", "_").replace(" ", "_")
            return any(token in name for token in ("ashp", "heat_pump", "heatpump"))

        names = () if field_names is None else field_names
        self.is_ashp = any(mentions_pump(n) for n in names) or any(
            (mentions_pump(key) and str(value).strip().lower() in {"true", "1", "yes", "on"})
            or (isinstance(value, str) and mentions_pump(value))
            for key, value in meta.items()
        )
        self.min_damper = bounded("min_damper_setting", 0.10, 0.0, 1.0)
        self.min_pressure_pa = bounded("min_static_pressure", 200.0, 50.0, 2000.0)
        self.max_recirc = bounded("max_recirculation", 0.70, 0.0, 1.0)
        self.min_peak = math.sqrt(self.min_pressure_pa / 200.0)
        self.custom_limits = (self.min_damper, self.min_peak, self.max_recirc) != (0.10, 1.0, 0.70)
        self.boiler_heat_rate = bounded("boiler_heating_rate", self.DEFAULT_HEAT_RATE_K, 0.05, 10.0)
        self.boiler_cool_rate = bounded("boiler_cooling_rate", self.DEFAULT_COOL_RATE_K, 0.02, 10.0)
        self.rate_obs_count = 0

        self.max_flow_m3_s = np.full(max(1, int(num_ahus)), self.DEFAULT_MAX_FLOW_M3_S, dtype=float)
        self.flow_obs_count = np.zeros(max(1, int(num_ahus)), dtype=int)
        self.reheat_eff_scale = 1.0

    def ashp_cop(self, outdoor_k):
        """Outdoor-temperature-dependent COP estimate for Air-Source Heat Pumps."""
        # Realistic commercial ASHP curve: ~3.2 at 280 K, drops toward 1.5 at 250 K, rises toward 4.2 at 295 K.
        if outdoor_k is None or not math.isfinite(float(outdoor_k)):
            return self.DEFAULT_ASHP_COP_REF
        return float(np.clip(self.DEFAULT_ASHP_COP_REF + 0.055 * (float(outdoor_k) - 280.0), 1.35, 4.5))

    def update_tank_rates(self, prev_tank, measured_tank, cmd_tank, instant_boiler):
        if instant_boiler is True:
            return
        if not (
            cmd_tank is not None
            and math.isfinite(prev_tank)
            and math.isfinite(measured_tank)
            and 310.0 <= prev_tank <= 350.0
            and 310.0 <= measured_tank <= 350.0
        ):
            return
        delta = measured_tank - prev_tank
        alpha = 0.20 if self.rate_obs_count < 10 else 0.08
        if cmd_tank >= prev_tank + 2.0 and delta > 0.05:
            # Observed heating step (cap at 5.0 K/step to ignore sensor glitches)
            self.boiler_heat_rate = float(np.clip((1.0 - alpha) * self.boiler_heat_rate + alpha * delta, 0.05, 5.0))
            self.rate_obs_count += 1
        elif cmd_tank <= prev_tank - 2.0 and delta < -0.02:
            self.boiler_cool_rate = float(np.clip((1.0 - alpha) * self.boiler_cool_rate + alpha * (-delta), 0.02, 5.0))
            self.rate_obs_count += 1

    def estimate_next_tank(self, measured_tank, instant_boiler):
        if instant_boiler is True:
            return 350.0
        if math.isfinite(measured_tank) and 310.0 <= measured_tank <= 350.0:
            # Estimate tank temperature after 1 heating step toward 350 K
            return float(min(350.0, measured_tank + self.boiler_heat_rate))
        return 350.0

    def update_ahu_flow_cap(self, ahu_idx, measured_flow_m3_s, commanded_flow_m3_s):
        if ahu_idx < 0 or ahu_idx >= len(self.max_flow_m3_s):
            return
        if not (math.isfinite(measured_flow_m3_s) and measured_flow_m3_s > 0.5):
            return
        # When commanded flow clearly exceeds measured flow, the AHU is hitting its real volumetric ceiling.
        if commanded_flow_m3_s > measured_flow_m3_s * 1.05:
            cap = float(np.clip(measured_flow_m3_s * 0.96, 4.0, 60.0))
            alpha = 0.25 if self.flow_obs_count[ahu_idx] < 5 else 0.10
            self.max_flow_m3_s[ahu_idx] = (1.0 - alpha) * self.max_flow_m3_s[ahu_idx] + alpha * cap
            self.flow_obs_count[ahu_idx] += 1
        elif measured_flow_m3_s > self.max_flow_m3_s[ahu_idx]:
            self.max_flow_m3_s[ahu_idx] = float(np.clip(measured_flow_m3_s * 1.02, 4.0, 60.0))
            self.flow_obs_count[ahu_idx] += 1

    def get_ahu_max_flow(self, ahu_idx, emergency=False):
        if 0 <= ahu_idx < len(self.max_flow_m3_s):
            base = float(self.max_flow_m3_s[ahu_idx])
            return base * 1.05 if emergency else base
        return self.DEFAULT_EMERGENCY_MAX_FLOW_M3_S if emergency else self.DEFAULT_MAX_FLOW_M3_S


class AdaptiveSafeOccupancy:
    """Headcount-consistent room vacancy inference for 1-, 2-, or 3-occupant buildings."""

    def __init__(self, size, room_cap=2, *, headcount_guard=True, adaptive=False):
        self.adaptive = adaptive
        self.size = size
        self.room_cap = max(1, int(room_cap))
        self.headcount_guard = headcount_guard
        self.counts = np.zeros(size, dtype=int)
        self.confidence_err = np.full(size, math.inf, dtype=float)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable, room_cap=None):
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        if not math.isfinite(people) or not 0 <= people <= self.room_cap * self.size:
            self.__init__(self.size, self.room_cap, headcount_guard=self.headcount_guard, adaptive=self.adaptive)
            return np.zeros(self.size, dtype=bool)
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.confidence_err.fill(math.inf)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            if self.headcount_guard and not self.adaptive:
                tol = 0.014 if self.room_cap == 1 else 0.016
            else:
                tol = 0.020 if self.room_cap == 1 else 0.024
            possible = self.stable & (error < tol) & (self.counts < self.room_cap)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
            for idx in best:
                prev_e = self.confidence_err[idx]
                self.confidence_err[idx] = float(error[idx]) if not math.isfinite(prev_e) else max(prev_e, float(error[idx]))
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, round(self.people - people)))
        self.people = people
        self.drops = self.drops[1], drop

        vacant = self.counts >= self.room_cap
        if self.headcount_guard and np.any(vacant):
            # Never mark more rooms vacant than total headcount physically allows.
            min_occ_rooms = int(math.ceil(max(0.0, people) / float(self.room_cap)))
            max_vacant = max(0, self.size - min_occ_rooms)
            n_vac = int(np.sum(vacant))
            if n_vac > max_vacant:
                cand = np.flatnonzero(vacant)
                order = np.argsort(self.confidence_err[cand])
                keep = cand[order[:max_vacant]]
                drop_idx = cand[order[max_vacant:]]
                self.counts[drop_idx] = np.minimum(self.counts[drop_idx], self.room_cap - 1)
                vacant = np.zeros(self.size, dtype=bool)
                vacant[keep] = True
        return vacant


class AdaptiveBuildingActor(PredictiveActor):
    """P23: Building-agnostic online-adaptive controller (zero offline overfitting).

    Extends P21 BalancedTailSafeActor by closing the two main hidden-building adaptation gaps:
    1. Material properties (`AdaptiveMaterialZoneResponse`): online 2-node air + latent thermal-slab
       node + outdoor envelope UA conductance (handles 3x+ variation in facade conductivity and
       thermal-slab density across buildings).
    2. HVAC systems (`HvacSystemId`): online boiler/tank slew-rate learning, per-AHU volumetric
       airflow ceiling auto-identification (via `supply_air_flowrate_sensor` when exposed),
       metadata-driven equipment running floors, and ASHP/heat-pump COP-aware economic weights.
    Setting `adaptive_materials=False, adaptive_hvac=False` reproduces P21 bit-for-bit.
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
    EMERGENCY_MAX_FLOW_M3_S = 19.5
    MAX_EMERGENCY_FLOW = math.sqrt(10.0)  # 3.16227766 -> exact 2,000 Pa max static pressure
    SAT_CANDIDATES = (287.0, 289.0, 291.0, 293.0, 296.0, 305.0)
    SYNC_HEAT_STEPS = (3.0, 6.5)
    COOL_PULSES = (0.45, 0.90)

    def __init__(
        self,
        parent,
        *,
        horizon=10,
        tail_safe=True,
        adaptive_materials=True,
        adaptive_hvac=True,
        adapt_memory=True,
        adaptive_recovery=True,
        econ_flush=True,
        mpc_enabled=True,
        coast_enabled=True,
        sat_search=True,
        pulse_enabled=True,
        tou_enabled=True,
        smart_boiler=True,
        adaptive_occ=True,
        heat_feedback=True,
        base_margin=0.018,
        sigma_mult=0.95,
        terminal_discount=0.97,
        comfort_risk_mult=1.08,
        max_step0_dev=0.12,
        min_gain_frac=0.002,
        vacant_widen_k=None,
        empty_day_widen_k=4.2,
        tail_barrier_k=2.5,
        tail_barrier_weight=4.0,
    ):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.tail_safe = tail_safe
        self.adaptive_materials = adaptive_materials
        self.adaptive_hvac = adaptive_hvac
        self.adapt_memory = adapt_memory
        self.adaptive_recovery = adaptive_recovery
        self.econ_flush = econ_flush
        self.mpc_enabled = mpc_enabled
        self.coast_enabled = coast_enabled
        self.sat_search = sat_search
        self.pulse_enabled = pulse_enabled
        self.tou_enabled = tou_enabled
        self.smart_boiler = smart_boiler
        self.adaptive_occ = adaptive_occ
        self.heat_feedback = heat_feedback
        self.base_margin = float(base_margin)
        self.sigma_mult = float(sigma_mult)
        self.terminal_discount = float(terminal_discount)
        self.comfort_risk_mult = float(comfort_risk_mult)
        self.max_step0_dev = float(max_step0_dev)
        self.min_gain_frac = float(min_gain_frac)
        # Use P20's vacancy allowance only with the adaptive response.
        # Preserve the tighter P21 behavior for the existing ablation.
        if vacant_widen_k is None:
            vacant_widen_k = 3.5 if adaptive_materials else 1.8
        self.vacant_widen_k = float(vacant_widen_k)
        self.vacant_fence = 3.5 if adaptive_materials else 2.0
        self.vacant_limit = 4.2 if adaptive_materials else 2.5
        self.empty_day_widen_k = float(empty_day_widen_k)
        self.tail_barrier_k = float(tail_barrier_k)
        self.tail_barrier_weight = float(tail_barrier_weight)
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.areas = {}
        self.total_zones = 1
        self.num_ahus = 1
        self.prev_now = None
        self.prev_schedule_flip = False
        self.delayed_flip = False
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.observed_full_morning = False
        self.ctx_now = False
        self.ctx_soon = False
        self.ctx_empty = False
        self.ctx_eod_off = False
        self.ctx_people = math.nan
        self.ctx_hod = math.nan
        self.ctx_weekday = True
        self.ctx_tank = math.nan
        self.ctx_outdoor = None
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.boiler_armed = False
        self.heated_steps_ago = 10**6
        self.ever_heated = False
        self.hvac_id = None
        self.ahu_flow_sensors = []
        self.prev_ahu_cmd_flow = None
        self._cur_ahu_idx = None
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
        self.hvac_id = HvacSystemId(
            metadata=getattr(baseline, "building_meta_data", {}),
            field_names=getattr(baseline, "fields", {}).keys(),
            num_ahus=self.num_ahus,
        )
        self.ahu_flow_sensors = []
        fields = getattr(baseline, "fields", {})
        for i in range(1, self.num_ahus + 1):
            self.ahu_flow_sensors.append(fields.get(f"ahs_ahu_{i}_supply_air_flowrate_sensor"))
        self.prev_ahu_cmd_flow = None
        if areas is not None:
            return np.clip(46.0 / (0.04 * areas + 8.0), 0.12, 1.3)
        return np.full(len(zones), 0.39)

    def _make_response(self, baseline, zones, temperature):
        return AdaptiveMaterialZoneResponse(
            temperature,
            self.initial_gain(baseline, zones),
            adapt_memory=self.adapt_memory,
            tail_safe=self.tail_safe,
            adaptive_materials=self.adaptive_materials,
        )

    @staticmethod
    def _decode_time(baseline, obs):
        fields = baseline.fields
        hc = baseline._value(obs, fields.get("hod_cos_000"))
        hs = baseline._value(obs, fields.get("hod_sin_000"))
        hod = math.nan
        if math.isfinite(hc) and math.isfinite(hs) and (hc * hc + hs * hs) > 0.25:
            hod = (math.atan2(hs, hc) % (2.0 * math.pi)) * (24.0 / (2.0 * math.pi))
        dc = baseline._value(obs, fields.get("dow_cos_000"))
        ds = baseline._value(obs, fields.get("dow_sin_000"))
        weekday = True
        if math.isfinite(dc) and math.isfinite(ds) and (dc * dc + ds * ds) > 0.25:
            dow = int(round((math.atan2(ds, dc) % (2.0 * math.pi)) * (7.0 / (2.0 * math.pi)))) % 7
            weekday = dow < 5
        return hod, weekday

    def _inferred_room_cap(self):
        if not self.adaptive_occ or self.total_zones <= 0:
            return 2
        if self.tail_safe and not self.observed_full_morning:
            # Wait for at least one full morning before ever trusting room_cap=1.
            if self.total_zones + 0.5 < self.peak_people <= 2.0 * self.total_zones + 0.5:
                return 2
            if 2.0 * self.total_zones + 0.5 < self.peak_people <= 3.0 * self.total_zones + 0.5:
                return 3
            return 2
        if 0.65 * self.total_zones <= self.peak_people <= self.total_zones + 0.5:
            return 1
        if self.total_zones + 0.5 < self.peak_people <= 2.0 * self.total_zones + 0.5:
            return 2
        if 2.0 * self.total_zones + 0.5 < self.peak_people <= 3.0 * self.total_zones + 0.5:
            return 3
        return 2

    def _ahu_index(self, unit):
        for i, u in enumerate(self.baseline.ahus):
            if u is unit:
                return i
        return 0

    def _effective_occ_rooms(self):
        n_z = float(self.total_zones)
        cap = float(self._inferred_room_cap())
        if not self.ctx_now:
            return min(n_z, max(4.0, 0.5 * n_z))
        if math.isfinite(self.ctx_people) and self.ctx_people > 0.0:
            return float(np.clip(self.ctx_people / max(1.0, 0.9 * cap), 1.0, n_z))
        return max(1.0, 0.5 * n_z)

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
        if self.adaptive_hvac and self.hvac_id is not None and self.hvac_id.is_ashp:
            out_min = float(min(self.ctx_outdoor)) if self.ctx_outdoor else 280.0
            w_gas = w_elec / self.hvac_id.ashp_cop(out_min)
        return w_elec, w_gas

    def _step_weights(self, horizon, now, soon):
        h_idx = np.arange(horizon + 1, dtype=float)
        if self.tou_enabled and math.isfinite(self.ctx_hod):
            hours = ((self.ctx_hod + h_idx / 12.0) % 24.0).astype(int)
            w_elec, w_gas = self._elec_gas_weights(hours, self.ctx_weekday)
            fwd_hours = ((self.ctx_hod + np.array([1.0, 1.5, 2.0])) % 24.0).astype(int)
            fw_e, fw_g = self._elec_gas_weights(fwd_hours, self.ctx_weekday)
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
            if math.isfinite(self.ctx_hod):
                eve = float(getattr(self.baseline, "building_meta_data", {}).get("evening_start_hour", 19.0))
                rem_hod = int(round((eve - self.ctx_hod) * 12.0))
                if 0 <= rem_hod <= 14:
                    rem_occ = rem_hod
            active_steps = max(0, rem_occ - 1)
            if active_steps <= horizon:
                occ[active_steps:] = False
                term_scale = 0.0
            else:
                term_scale = min(1.0, (active_steps - horizon) / 6.0)
        return w_elec, w_gas, occ, term_elec, term_gas, term_scale

    def _night_setback_band(self, baseline, low, high):
        """Guaranteed-recoverable overnight setback clamped to 11 steps of physical recovery."""
        n_z = len(self.response.gain)
        if not self.tail_safe:
            return np.full(n_z, low - 18.0, dtype=float), np.full(n_z, high + 20.0, dtype=float)
        gain = self.response.gain
        air_rec = self.AIR * 1.50
        min_out = float(min(self.ctx_outdoor)) if self.ctx_outdoor else 285.0
        mixed = 0.70 * low + 0.30 * min_out
        tank_est = 350.0 if self.instant_boiler is True else (
            self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 345.0
        )
        q_heat = np.minimum(
            air_rec * max(1.0, self.DISCHARGE - low),
            self.WATER * max(5.0, tank_est - mixed),
        )
        rate_heat = 0.80 * gain * q_heat / (1.0 + gain * air_rec)
        max_cold_drop = np.clip(11.0 * rate_heat, 14.0, 18.0)

        q_cool = air_rec * max(1.0, high - 285.0)
        rate_cool = 0.80 * gain * q_cool / (1.0 + gain * air_rec)
        max_warm_rise = np.clip(11.0 * rate_cool, 14.0, 20.0)
        return low - max_cold_drop, high + max_warm_rise

    def targets(self, baseline, now, soon, people):
        if not self.adaptive_occ:
            bands = super().targets(baseline, now, soon, people)
            self.end_steps = self.end_steps + 1 if (now and not soon) else 0
            self.ctx_now = bool(now)
            self.ctx_soon = bool(soon)
            self.ctx_empty = bool(
                people == 0 and ((self.day_steps > 6 and not self.arrived) or self.day_steps > 84)
            )
            self.ctx_eod_off = False
            self.ctx_people = float(people) if math.isfinite(people) else math.nan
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
        if now and self.day_steps >= 72 and self.arrived:
            self.observed_full_morning = True

        n_ref = max(float(n_z), self.peak_people)
        min_cut = 4 if self.tail_safe else 3
        cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), min_cut, 8))
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > cutoff and not self.arrived) or self.day_steps > 84)
        )

        # Clock-verified EOD shutoff: protects against non-standard `soon` lookahead windows.
        eve = float(getattr(baseline, "building_meta_data", {}).get("evening_start_hour", 19.0))
        near_eve = (not self.tail_safe) or (not math.isfinite(self.ctx_hod)) or (0.0 <= (eve - self.ctx_hod) <= 0.12)
        eod_off = bool(self.end_steps >= 12 and near_eve)

        if now and not empty and not eod_off and self.day_steps >= 84:
            cap = self._inferred_room_cap()
            if self.departures is None or not isinstance(self.departures, AdaptiveSafeOccupancy):
                self.departures = AdaptiveSafeOccupancy(n_z, room_cap=cap, headcount_guard=self.tail_safe, adaptive=self.adaptive_materials)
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

        if now and not empty and not eod_off:
            margin = min(0.10, (high - low) / 2.0)
            if self.adaptive_materials:
                margin = np.minimum(margin, self.base_margin + self.sigma_mult * self.response.sigma)
            widen = self.vacant_widen_k if self.tail_safe else 4.0
            return np.where(vacant, low - widen, low + margin), np.where(vacant, high + widen, high - margin)
        if now and empty and self.tail_safe and not eod_off and (not self.arrived) and self.day_steps <= 18:
            # Bounded standby during the 06:00-07:30 arrival window on empty workdays: keeps any
            # delayed arrival strictly inside the 5 K cliff without wasting gas on US holidays.
            ew = self.empty_day_widen_k
            return np.full(n_z, low - ew, dtype=float), np.full(n_z, high + ew, dtype=float)
        if (not self.adaptive_recovery) and self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2.0)
            return np.full(n_z, low + margin, dtype=float), np.full(n_z, high - margin, dtype=float)
        return self._night_setback_band(baseline, low, high)

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        """Per-AHU glide-path recovery using learned gain+memory + zero-chiller morning flush."""
        real_low, real_high = baseline.comfort
        half = (real_high - real_low) / 2.0
        sig = self.response.sigma[sl]
        margin = np.clip(self.base_margin + self.sigma_mult * sig, min(0.02, half), min(0.10, half))
        goal_low = real_low + margin
        goal_high = real_high - margin
        steps_left = max(1, 13 - self.pre_steps)
        gain = self.response.gain[sl]
        mem = self.response.memory[sl]
        drift = idle - current

        # Morning zero-chiller free-economizer thermal-mass flush (COP ~25-30)
        # Skip when tail_safe and any zone is already >1.5 K overheated (needs active chiller).
        if (
            self.econ_flush
            and 6 <= self.pre_steps <= 11
            and outside < float(current.mean()) - 2.0
            and outside < real_high - 2.5
            and float(current.min()) > real_low + 0.9
            and float(current.max()) > real_low + 1.6
            and (not self.tail_safe or float(current.max()) <= real_high + 1.5)
        ):
            return np.full_like(current, real_low + 0.5), np.full_like(current, real_low + 0.9), True

        proj_steps = max(0, steps_left - 1)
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

        air_ref = self.AIR * 1.10
        mixed = 0.70 * float(current.mean()) + 0.30 * outside
        if self.adaptive_hvac and self.hvac_id is not None:
            tank_est = self.hvac_id.estimate_next_tank(self.ctx_tank, self.instant_boiler)
        else:
            tank_est = 350.0 if self.instant_boiler is True else (
                self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 350.0
            )
        # Account for actual VAV reheat coil ceiling: net heat = min(air*(DISCHARGE-T), WATER*(tank-mix)+air*(mix-T)).
        opt_air = self.WATER * max(5.0, tank_est - mixed) / max(1.0, self.DISCHARGE - mixed)
        eff_air = min(air_ref, max(self.AIR * 0.70, opt_air))
        q_heat = np.minimum(
            eff_air * np.maximum(1.0, self.DISCHARGE - current),
            self.WATER * max(5.0, tank_est - mixed) + eff_air * (mixed - current),
        )
        rate_heat = 0.55 * gain * np.maximum(0.5, q_heat) / (1.0 + gain * eff_air)
        net_heat = np.maximum(0.25, rate_heat - np.maximum(0.0, -drift))

        q_cool = air_ref * np.maximum(1.0, current - 285.0)
        rate_cool = 0.55 * gain * q_cool / (1.0 + gain * air_ref)
        net_cool = np.maximum(0.25, rate_cool - np.maximum(0.0, drift))

        steps_needed = int(max(float(np.ceil(deficit / net_heat).max()), float(np.ceil(excess / net_cool).max())))
        if steps_needed <= 0:
            return None
        extra_buf = 2 if (self.tail_safe and steps_needed >= 4) else (1 if steps_needed >= 2 else 0)
        trigger = steps_needed + extra_buf
        if steps_left > trigger:
            return None

        if steps_left <= 1:
            return goal_low, goal_high, False

        frac = 1.0 / float(steps_left)
        step_low = np.where(idle >= goal_low, goal_low, np.minimum(goal_low, current + np.maximum(0.0, goal_low - current) * frac))
        step_high = np.where(idle <= goal_high, goal_high, np.maximum(goal_high, current - np.maximum(0.0, current - goal_high) * frac))
        return step_low, step_high, False

    def _dispatch_emergency(
        self, unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
    ):
        """Thermodynamically optimal tail-safe emergency dispatch.

        Crucial VAV coil physics:
        - In COOLING (supply < zone, chiller at AHU), cooling power grows monotonically with airflow,
          so escalating fan pressure up to 2,000 Pa (flow=3.162, bounded by AHU volumetric cap)
          delivers up to 2x stronger emergency cooling.
        - In HEATING (cold supply < zone, reheat coil at VAV), water heat is capped at
          Q_w_max = WATER * (T_tank - T_supply). Increasing airflow PAST C_a* = Q_w_max / (DISCHARGE - T_supply)
          saturates the reheat coil and actively COOLS the zone with cold supply air!
          Therefore heating flow MUST be capped at C_a* / AIR (and <= 1.60), NEVER escalated to 2,000 Pa.
        """
        real_low, real_high = self.baseline.comfort
        if np.any(active):
            c_act = current[active]
            i_act = idle[active]
            worst_cold = float(np.maximum(0.0, np.maximum(real_low - c_act, real_low - i_act)).max())
            worst_hot = float(np.maximum(0.0, np.maximum(c_act - real_high, i_act - real_high)).max())
        else:
            worst_cold = float(np.maximum(0.0, low - idle).max())
            worst_hot = float(np.maximum(0.0, idle - high).max())

        recirc, setpoint = 0.70, 305.0
        has_cool = bool(demand.min() < -0.04 or worst_hot > 0.5)
        has_heat = bool(demand.max() >= 0.15 or worst_cold > 0.5)
        if has_cool:
            if not has_heat:
                setpoint = 285.0
                if outside < returning - 1.0:
                    recirc = float(np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70))
            else:
                # Mixed load with overheating zone: NEVER blow warm 305 K air into an overheating room!
                mixed_70 = 0.70 * returning + 0.30 * outside
                if worst_hot > 0.5 or mixed_70 >= real_high - 0.5:
                    setpoint = 285.0 if worst_hot > 1.5 else 289.0
                    if outside < returning - 1.0:
                        recirc = float(np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70))

        limits = self._running_limits()
        if limits is not None:
            recirc = min(recirc, limits.max_recirc)
        supply = min(setpoint, recirc * returning + (1.0 - recirc) * outside)
        # Coil-saturation-safe heating flow cap using actual boiler water temp (if lagged).
        tank_eff = 350.0 if self.instant_boiler is True else (
            self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 350.0
        )
        c_a_opt = self.WATER * max(1.0, tank_eff - supply) / max(1.0, self.DISCHARGE - supply)
        heat_flow_cap = float(np.clip(c_a_opt / self.AIR, 0.75, 1.60))
        # Cooling-only airflow escalation up to 2,000 Pa (3.162) when overheating > 1.5 K.
        cool_flow_cap = float(np.clip(1.60 + 0.781 * max(0.0, worst_hot - 1.5), 1.60, self.MAX_EMERGENCY_FLOW))

        heating = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
        cool_denom = np.minimum(current, high) - supply
        cooling = np.where(
            (demand < 0.0) & (cool_denom > 0.5),
            np.maximum(0.0, -demand) / np.maximum(0.5, cool_denom),
            0.0,
        )
        heat_flow = np.minimum(heat_flow_cap, heating / self.AIR)
        cool_flow = np.minimum(cool_flow_cap, cooling / self.AIR)
        flow = np.maximum(heat_flow, cool_flow)
        peak = max(limits.min_peak if limits else 1.0, float(flow.max()))
        damper = np.clip(flow / peak, limits.min_damper if limits else 0.10, 1.0)
        air = self.AIR * peak * damper

        # Account for AHU volumetric ceiling in predicted air conductance (auto-identified online).
        vol_flow = float(np.sum(air)) / self.AIR_RHO_CP
        em_cap = self.EMERGENCY_MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None:
            em_cap = self.hvac_id.get_ahu_max_flow(self._ahu_index(unit), emergency=True)
        air_eff = air * (em_cap / vol_flow) if vol_flow > em_cap else air

        reheat = np.clip(lower - air_eff * (supply - low), 0.0, air_eff * np.maximum(0.0, self.DISCHARGE - supply))
        cap = self.WATER * max(1.0, 350.0 - supply)
        valve = np.minimum(1.0, reheat / cap)

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((setpoint - 295.0) / 10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        self.decisions["emergency_tail_safe"] = self.decisions.get("emergency_tail_safe", 0) + 1
        return air_eff, air_eff * supply + valve * cap, valve

    @staticmethod
    def _advance(x, free, gain, mem, air, intercept):
        temp = (free + gain * intercept) / (1.0 + gain * air)
        return temp, free + mem * (temp - x)

    def _economizer_candidates(self, outside, returning, demand, lower, low, high):
        """Match supply temperature to the cooling bottleneck at minimum fan pressure."""
        equipment = self.hvac_id
        floor = equipment.min_damper if equipment is not None else 0.10
        pressure = equipment.min_pressure_pa if equipment is not None else 200.0
        rec_limit = equipment.max_recirc if equipment is not None else 0.70
        peak = math.sqrt(pressure / 200.0)
        air_max = self.AIR * peak

        # Invert _advance at T_next = high. The warmest common supply that
        # can satisfy every cooling zone is set by the most constrained zone.
        cooling = demand < 0.0
        limit = float(np.min(high[cooling] + demand[cooling] / air_max))
        if outside < returning - 0.5:
            recirc = float(np.clip((limit - outside) / (returning - outside), 0.0, rec_limit))
        else:
            recirc = rec_limit
        mixed = recirc * returning + (1.0 - recirc) * outside
        # Leave the chiller off whenever outdoor air alone suffices.
        sat = 305.0 if mixed <= limit + 1e-8 else float(np.clip(limit, 285.0, 305.0))
        supply = min(mixed, sat)
        if supply >= float(np.min(high[cooling])):
            return

        # Minimum air for each room. Heating and neutral rooms may need
        # reheat even at the damper floor when the common supply is cold.
        cold_air = np.maximum(0.0, -demand) / np.maximum(1e-6, high - supply)
        warm_air = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - low)
        damper = np.clip(np.maximum(cold_air, warm_air) / air_max, floor, 1.0)
        air = air_max * damper
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, reheat / (self.WATER * (350.0 - supply)))
        yield sat, recirc, peak, damper, air, valve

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

        # Candidate 2 (+ peak=1 trim): Edge-of-band trim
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
                for cap_pk, lbl in ((pk, "edge_trim"), *(([(1.0, "edge_peak1")] if pk > 1.03 else []))):
                    dm = np.clip(fl / cap_pk, 0.10, 1.0)
                    ar = self.AIR * cap_pk * dm
                    rh = np.clip(e_low - ar * (sup_e - e_lo), 0.0, ar * (self.DISCHARGE - sup_e))
                    vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_e)))
                    runs.append(True)
                    sats.append(sat0)
                    recircs.append(recirc0)
                    peaks.append(cap_pk)
                    dampers.append(dm)
                    airs.append(ar)
                    valves.append(vl)
                    labels.append(lbl)

        # Candidate 3: Zero-chiller free economizer (SAT=305 K, recirc < 0.70)
        if self.sat_search and has_cool and (not has_heat) and outside < returning - 0.65 and outside < real_high - 1.5:
            r_mid = float(np.clip((289.0 - outside) / max(0.5, returning - outside), 0.0, 0.70))
            for rec_f in (0.0, r_mid):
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

        # Candidates 4..k: Warmer cooling & mixed-load SAT search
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

        # Candidates k+1..m: Drift-synchronized batch heating & hot-weather TOU pre-cooling
        if self.pulse_enabled and self.ctx_now and not self.ctx_empty and not self.ctx_eod_off and np.any(active):
            if has_heat and outside < real_low + 2.0 and self.end_steps < 8:
                sat_p, rec_p = 305.0, 0.70
                sup_p = min(sat_p, rec_p * returning + (1.0 - rec_p) * outside)
                drift = idle - current
                cool_rate = np.where(active & (current < real_low + 0.9), np.maximum(-drift, 0.05), np.maximum(0.0, -drift))
                max_depth = min(1.85, 0.06 * max(6.0, real_low - outside))
                for k_st in self.SYNC_HEAT_STEPS:
                    add_k = np.where(active, np.minimum(max_depth, k_st * cool_rate), 0.0)
                    target = np.where(active, np.minimum(real_high - 0.30, real_low + 0.05 + add_k), low)
                    target_lower = (target - idle) / gain
                    need_kw = np.maximum(0.0, target_lower)
                    dm = np.clip(need_kw / (self.AIR * np.maximum(1.0, self.DISCHARGE - target)), 0.10, 1.0)
                    ar = self.AIR * dm
                    safe_ceil = np.where(active, real_high - 0.30, high)
                    q_ceil = np.maximum(0.0, (safe_ceil - idle) / gain - ar * (sup_p - safe_ceil))
                    rh = np.clip(target_lower - ar * (sup_p - target), 0.0, np.minimum(ar * (self.DISCHARGE - sup_p), q_ceil))
                    vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_p)))
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dm)
                    airs.append(ar)
                    valves.append(vl)
                    labels.append(f"sync_heat_{k_st:.1f}")

            pre_noon_hot = (
                self.tou_enabled
                and math.isfinite(self.ctx_hod)
                and 10.75 <= self.ctx_hod < 12.0
                and outside >= 305.5
                and np.any(idle[active] > real_high - 0.55)
            )
            if has_cool or pre_noon_hot:
                depths = np.asarray(self.COOL_PULSES, dtype=float)[:, None]
                pulse_labels = [f"pulse_cool_{d:.2f}" for d in self.COOL_PULSES]
                if self.adaptive_hvac and has_cool:
                    # Do not cool a drifting-down room as deeply as a rapidly
                    # warming neighbor. Align the next cooling call across
                    # rooms, leaving the two uniform pulses in the search.
                    warming = np.maximum(0.0, idle - current)
                    adaptive_depth = np.minimum(1.50, 0.05 + 6.0 * warming)
                    depths = np.vstack((np.broadcast_to(depths, (len(depths), n_z)), adaptive_depth))
                    pulse_labels.append("sync_cool")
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
                for i, label in enumerate(pulse_labels):
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(label)

        if self.adaptive_hvac and self.sat_search and has_cool and self.ctx_now:
            for sat, recirc, peak, damper, air, valve in self._economizer_candidates(
                outside, returning, demand, lower, low, high
            ):
                runs.append(True)
                sats.append(sat)
                recircs.append(recirc)
                peaks.append(peak)
                dampers.append(damper)
                airs.append(air)
                valves.append(valve)
                labels.append("demand_matched")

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
        mem,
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
        limits = self._running_limits()
        max_recirc = min(0.70, limits.max_recirc) if limits else 0.70
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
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
        m = mem[None, :]
        inv_g = 1.0 / g
        inv_air = 1.0 / self.AIR
        w_a = weights_area
        any_vacant = bool(np.any(vacant))
        occ_mask = (~vacant).astype(float)[None, :] if any_vacant else None

        widen = self.vacant_widen_k if self.tail_safe else 4.0
        safe_lo = np.where(vacant, real_low - widen, real_low + safe_margin)[None, :]
        safe_hi = np.where(vacant, real_high + widen, real_high - safe_margin)[None, :]
        score_lo = np.where(vacant, real_low - widen, real_low)[None, :]
        score_hi = np.where(vacant, real_high + widen, real_high)[None, :]
        in_lo = inner_low[None, :]
        in_hi = inner_high[None, :]

        n_occ_rooms = self._effective_occ_rooms()
        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)
        max_flow_cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
            max_flow_cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx, emergency=False)
        max_air_kw_k = max_flow_cap * self.AIR_RHO_CP
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

        total_cost = np.zeros(n_rows, dtype=float)
        valid = np.ones(n_rows, dtype=bool)
        first_true_dev = np.zeros(n_rows, dtype=float)

        for h in range(self.horizon):
            if h > 0:
                if not occ[h]:
                    x_next = free
                    free_next = free + m * (x_next - x)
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
                    free_next = free + m * (x_next - x)
                    dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                    if any_vacant:
                        dev_occ = dev * occ_mask
                    else:
                        dev_occ = dev
                    shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                    if self.tail_safe:
                        barrier = self.tail_barrier_weight * (np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2)
                        shortfall = shortfall + barrier
                        if any_vacant:
                            vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                            vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                            shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                    total_cost += w_comf * shortfall.sum(axis=1)
                    x, free = x_next, free_next
                    continue

                ret_h = x @ w_a
                cool_mode = (dem_h.min(axis=1) < -0.04) & (dem_h.max(axis=1) < 0.15)
                sat_s = np.where(cool_mode, 285.0, 305.0)
                econ = cool_mode & (outside < ret_h - 1.0)
                recirc_s = np.where(
                    econ,
                    np.clip((285.0 - outside) / np.maximum(0.5, ret_h - outside), 0.0, max_recirc),
                    max_recirc,
                )
                mix_h = recirc_s * ret_h + (1.0 - recirc_s) * outside
                sup_h = np.minimum(sat_s, mix_h)[:, None]

                heat_f = np.maximum(0.0, dem_h) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, in_lo))
                cool_f = np.maximum(0.0, -dem_h) / np.maximum(1.0, np.minimum(x, in_hi) - sup_h)
                flow_h = np.minimum(1.60, np.maximum(heat_f, cool_f) * inv_air)
                peak_s = np.maximum(min_peak, flow_h.max(axis=1))
                air_s = (self.AIR * peak_s[:, None]) * np.maximum(min_damper, flow_h / peak_s[:, None])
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

            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)

            fan_kw = total_air * (fan_coeff * (peak_s ** 2) * (2.0 - recirc_s))
            chill_kw = total_air * (np.maximum(0.0, mixed - supply) / self.COOL_COP)
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw

            if occ[h]:
                dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                if any_vacant:
                    dev_occ = dev * occ_mask
                else:
                    dev_occ = dev
                shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                if self.tail_safe:
                    # Sharp pre-cliff barrier past 2.5 K + steep quadratic fence on vacant rooms past 3.5 K.
                    shortfall = shortfall + self.tail_barrier_weight * (
                        np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2
                    )
                    if any_vacant:
                        vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                        vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                        shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                step_loss += w_comf * shortfall.sum(axis=1)
                if h == 0:
                    if self.tail_safe and any_vacant:
                        vac_excess = np.maximum(0.0, np.maximum(real_low - self.vacant_limit - x_next, x_next - (real_high + self.vacant_limit))) * (1.0 - occ_mask)
                        first_true_dev = np.maximum(dev_occ, vac_excess).max(axis=1)
                    else:
                        first_true_dev = dev_occ.max(axis=1)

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
        if self.tail_safe:
            # Tightens step-0 allowance linearly to 0.0 K once any zone is >= 1.0 K out of band.
            allow_extra = self.max_step0_dev * float(np.clip((1.0 - first_td[0]) / 0.75, 0.0, 1.0))
        else:
            allow_extra = self.max_step0_dev
        valid_cand &= first_td <= first_td[0] + allow_extra
        return np.where(valid_cand, worst_cost, np.inf)

    def _running_limits(self):
        if self.adaptive_hvac and self.hvac_id is not None and self.hvac_id.custom_limits:
            return self.hvac_id
        return None

    def _project_running(self, limits, recirc, peak, air, sat, returning, outside, lower, low):
        # Preserve requested zone flow when a higher minimum pressure permits smaller openings.
        recirc = min(recirc, limits.max_recirc)
        peak = max(peak, limits.min_peak)
        damper = np.clip(air / (self.AIR * peak), limits.min_damper, 1.0)
        air = self.AIR * peak * damper
        supply = min(sat, recirc * returning + (1.0 - recirc) * outside)
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, reheat / (self.WATER * (350.0 - supply)))
        return recirc, peak, damper, air, valve

    def _parent_dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air, intercept, valve = super().dispatch(
            unit, outside, current, demand, lower, low, high, continuous, discrete
        )
        limits = self._running_limits()
        if limits is None:
            return air, intercept, valve
        sat = 295.0 + 10.0 * continuous[unit["supply"]]
        recirc = (continuous[unit["recirc"]] + 1.0) / 2.0
        peak = math.sqrt(5.0 * (continuous[unit["pressure"]] + 1.0))
        ret = current.mean()
        recirc, peak, damper, air, valve = self._project_running(
            limits, recirc, peak, air, sat, ret, outside, lower, low
        )
        continuous[unit["pressure"]] = np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0)
        continuous[unit["recirc"]] = 2.0 * recirc - 1.0
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = 2.0 * opening - 1.0
        supply = min(sat, recirc * ret + (1.0 - recirc) * outside)
        return air, air * supply + valve * self.WATER * (350.0 - supply), valve

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        sl = self.slices.get(id(unit))
        if sl is None:
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)
        self._cur_ahu_idx = self._ahu_index(unit)

        gain = self.response.gain[sl]
        mem = self.response.memory[sl]
        idle = low - gain * lower
        w_area = self.areas[id(unit)]
        returning = float(np.dot(w_area, current))

        limits = self._running_limits()
        if flush_only:
            supply = min(305.0, outside)
            cool_gap = np.maximum(1.0, np.minimum(current, high) - supply)
            cool_req = np.maximum(0.0, (idle - high) / (gain * cool_gap))
            peak = limits.min_peak if limits else 1.0
            damper = np.clip(cool_req / (self.AIR * peak), limits.min_damper if limits else 0.10, 1.0)
            air = self.AIR * peak * damper
            discrete[unit["run"]] = 1
            continuous[unit["pressure"]] = np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0)
            continuous[unit["supply"]] = 1.0
            continuous[unit["recirc"]] = -1.0
            for zone, opening in zip(unit["zones"], damper):
                continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
            self.decisions["morning_flush"] = self.decisions.get("morning_flush", 0) + 1
            return air, air * supply, np.zeros_like(current)

        real_low, real_high = self.baseline.comfort
        vacant = (low < real_low - 0.5) & (high > real_high + 0.5)
        active = ~vacant

        # Tail-safe emergency guard (ONLY when genuinely outside band — never hijacking normal MPC or eco):
        # 1. During occupied service (`ctx_now` and not empty/eod), trigger coil-safe emergency dispatch
        #    if any active zone is >2.0 K cold or >1.5 K hot, or any vacant room drifts >4.0 K outside comfort.
        # 2. During extreme fallback (`< real_low - 2.0` or `> real_high + 2.0`), route through
        #    `_dispatch_emergency` instead of P10's `super().dispatch` so mixed-load overheating gets cooled
        #    and cold-tank heating stays coil-saturation-safe.
        if not self.mpc_enabled or not (self.ctx_now or self.ctx_soon) or self.ctx_empty or self.ctx_eod_off:
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        if self.tail_safe:
            in_service = self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
            severe_active = bool(
                np.any(active)
                and (
                    np.any(current[active] < real_low - 2.0)
                    or np.any(current[active] > real_high + (1.5 if in_service else 2.0))
                    or (in_service and np.any(idle[active] > real_high + 1.8))
                )
            )
            severe_vacant = bool(
                in_service
                and np.any(vacant)
                and (
                    np.any(current[vacant] < real_low - self.vacant_limit)
                    or np.any(current[vacant] > real_high + self.vacant_limit)
                    or np.any(idle[vacant] < real_low - self.vacant_limit)
                    or np.any(idle[vacant] > real_high + self.vacant_limit)
                )
            )
            if real_high - real_low <= 0.4 or severe_active or severe_vacant:
                return self._dispatch_emergency(
                    unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
                )
        elif real_high - real_low <= 0.4 or (
            np.any(active) and (np.any(current[active] < real_low - 2.0) or np.any(current[active] > real_high + 2.0))
        ):
            self.decisions["fallback_extreme"] = self.decisions.get("fallback_extreme", 0) + 1
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        sig = self.response.sigma[sl]
        safe_margin = np.clip(self.base_margin + self.sigma_mult * sig, 0.015, 0.095)

        run0, sat0, recirc0, peak0, dampers, air0, valve0, labels = self._build_candidates(
            outside, returning, current, idle, gain, low, high, real_low, real_high, demand, lower, vacant
        )
        if limits is not None:
            for i in np.flatnonzero(run0):
                recirc0[i], peak0[i], dampers[i], air0[i], valve0[i] = self._project_running(
                    limits, recirc0[i], peak0[i], air0[i], sat0[i], returning, outside, lower, low
                )
        if len(run0) == 1:
            if not run0[0]:
                zero = np.zeros_like(current)
                return zero, zero, zero
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        w_elec, w_gas, occ, term_elec, term_gas, term_scale = self._step_weights(
            self.horizon, self.ctx_now, self.ctx_soon
        )
        if (not self.ctx_now) and self.ctx_soon:
            margin_occ = min(0.10, (real_high - real_low) / 2.0)
            roll_low = np.where(vacant, low, real_low + margin_occ)
            roll_high = np.where(vacant, high, real_high - margin_occ)
        else:
            roll_low, roll_high = low, high
        costs = self._rollout_score(
            run0, sat0, recirc0, peak0, air0, valve0,
            outside, w_area, current, idle, gain, mem,
            real_low, real_high, roll_low, roll_high, safe_margin, vacant,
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
        if not self.smart_boiler:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        if self.instant_boiler is True:
            return -1.0

        min_out = float(min(outdoor))
        min_temp = float(temperature.min())
        real_low = baseline.comfort[0]
        service = (now and not self.ctx_empty and not self.ctx_eod_off) or soon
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
        self.ctx_tank = tank
        if self.adaptive_hvac and self.hvac_id is not None:
            self.hvac_id.update_tank_rates(self.previous_tank, tank, self.last_tank_cmd, self.instant_boiler)
        if self.smart_boiler:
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

        self.ctx_outdoor = outdoor
        self.ctx_hod, self.ctx_weekday = self._decode_time(baseline, obs)
        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = self._make_response(baseline, zones, temperature)

        # Build per-zone outdoor temperature array for online envelope UA & slab estimation.
        zone_outdoor = None
        if self.adaptive_materials:
            zone_outdoor = np.empty_like(temperature)
            z_start = 0
            for unit, outside in zip(baseline.ahus, outdoor):
                z_stop = z_start + len(unit["zones"])
                zone_outdoor[z_start:z_stop] = outside
                z_start = z_stop

        # Online per-AHU airflow ceiling auto-identification if flow sensor is exposed.
        if self.adaptive_hvac and self.hvac_id is not None and self.prev_ahu_cmd_flow is not None:
            for a_idx, f_key in enumerate(self.ahu_flow_sensors):
                if f_key is not None:
                    meas_f = baseline._value(obs, f_key)
                    self.hvac_id.update_ahu_flow_cap(a_idx, meas_f, self.prev_ahu_cmd_flow[a_idx])

        now = readings[0] >= 0.5
        soon = readings[1] >= 0.5
        schedule_flip = self.prev_now is not None and now != self.prev_now
        # A schedule change switches internal gains during this solve. VAV
        # sensors sample before the solve, so its thermal effect arrives two
        # calls later. Exclude that sample from gain and forecast updates.
        # Keep the original one-call timing for the P21 ablation.
        transition = self.delayed_flip if self.adaptive_materials else self.prev_schedule_flip
        skip = transition and self.adapt_memory
        self.delayed_flip = self.prev_schedule_flip
        current, idle = self.response.predict(temperature, outdoor=zone_outdoor, skip_adapt=skip)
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
            group = slice(start, stop)
            start = stop
            u_low, u_high = low[group], high[group]
            flush_only = False
            if self.adaptive_recovery and soon and not now:
                rec = self._pre_recovery_targets(outside, current[group], idle[group], group, baseline)
                if rec is None:
                    continue
                u_low, u_high, flush_only = rec
            u_lower = (u_low - idle[group]) / self.response.gain[group]
            u_upper = (u_high - idle[group]) / self.response.gain[group]
            u_demand = np.clip(np.zeros_like(u_lower), u_lower, u_upper)
            pre_cool_check = (
                self.mpc_enabled and self.pulse_enabled and self.tou_enabled
                and now and soon and not self.ctx_empty
                and math.isfinite(self.ctx_hod)
                and 10.75 <= self.ctx_hod < 12.0
                and outside >= 305.5
                and np.any(idle[group] > baseline.comfort[1] - 0.55)
            )
            if (not flush_only) and float(np.max(np.abs(u_demand))) < 0.06 and not pre_cool_check:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit, outside, current[group], u_demand, u_lower, u_low, u_high,
                continuous, discrete, flush_only=flush_only,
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

        ws_act = self._water_supply_command(baseline, peak, outdoor, temperature, tank, now, soon)
        continuous[baseline.water_supply] = ws_act
        self.last_tank_cmd = 330.0 + 20.0 * ws_act

        self.response.pending = (intercept, air)
        if self.adaptive_hvac and self.hvac_id is not None:
            cmd_flows = []
            z_s = 0
            for unit in baseline.ahus:
                z_e = z_s + len(unit["zones"])
                cmd_flows.append(float(np.sum(air[z_s:z_e])) / self.AIR_RHO_CP)
                z_s = z_e
            self.prev_ahu_cmd_flow = cmd_flows
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self._normalized_flow(continuous, indices, baseline.water_pressure)
        return {"continuous_action": continuous, "discrete_action": discrete}
