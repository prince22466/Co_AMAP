# V61 overlay: one heat-neutral valve exchange before opening.
class ArrivalRescueActor(AdaptiveBuildingActor):
    """Offer one conservative reheat split on an AHU V53 already runs."""

    MAX_VALVE_SHIFT = 0.05
    DONOR_RESERVE_K = 0.30
    ARRIVAL_MISS_K = 0.20
    MIN_ARRIVAL_GAIN_K = 0.025

    def reset(self):
        super().reset()
        # V53 may reset its model on an invalid observation midmorning.
        # Keep the one-shot latch through that internal reset, but never
        # through a public reset or a different building.
        if not getattr(self, "_v61_applying", False):
            self._v61_used = set()
            self._v61_episode_baseline = None
            self._v61_obs = None
        self._v61_air_fields = {}

    def initial_gain(self, baseline, zones):
        gain = super().initial_gain(baseline, zones)
        names = {index: name for name, index in baseline.fields.items()}
        for unit in baseline.ahus:
            key = names.get(unit.get("outdoor"), "")
            suffix = "outside_air_temperature_sensor"
            if key.endswith(suffix):
                prefix = key[:-len(suffix)]
                self._v61_air_fields[id(unit)] = (
                    baseline.fields.get(prefix + "supply_air_temperature_sensor"),
                    baseline.fields.get(prefix + "supply_air_flowrate_sensor"),
                    baseline.fields.get(prefix + "recirculation_percentage_command"),
                )
        return gain

    def apply(self, baseline, obs, nominal):
        if self._v61_episode_baseline is not baseline:
            self._v61_used.clear()
            self._v61_episode_baseline = baseline
        self._v61_obs = obs
        self._v61_applying = True
        try:
            return super().apply(baseline, obs, nominal)
        finally:
            self._v61_applying = False
            self._v61_obs = None

    def targets(self, baseline, now, soon, people):
        lo, hi = super().targets(baseline, now, soon, people)
        # Re-arm only after ordinary occupied operation or confirmed
        # off-hours, not on a brief schedule-flag glitch at opening.
        near_open = math.isfinite(self.ctx_hod) and abs(baseline.morning - self.ctx_hod) < 1.0
        if self.day_steps >= 12 or (not now and not soon and not near_open):
            self._v61_used.clear()
        return lo, hi

    def _v61_steps_to_open(self):
        if (self.ctx_now or not self.ctx_soon or self.ctx_empty or self.ctx_eod_off
                or self.pre_steps < 2 or not (math.isfinite(self.ctx_hod) and self.ctx_people == 0)):
            return None
        minutes = 60.0 * (self.baseline.morning - self.ctx_hod)
        if not -0.10 <= minutes <= 15.10:
            return None
        return int(np.clip(math.ceil((minutes - 0.10) / 5.0), 1, 3))

    def _v61_air_evidence(self, unit, current, outside, sat, recirc, air):
        """Use measured flow, command continuity, and a mixed-air interval.

        The AHU's reported supply-temperature sensor echoes its setpoint,
        not delivered SAT. Never treat that echo as independent evidence
        of the mixed-air temperature or as a physical bound on it.
        """
        if self._v61_obs is None:
            return None
        required = self._v61_air_fields.get(id(unit))
        if required is None or any(index is None for index in required):
            return None
        ti, fi, ri = required
        baseline = self.baseline
        obs = self._v61_obs
        setpoint_echo = baseline._value(obs, ti)
        flow = baseline._value(obs, fi)
        actual_recirc = baseline._value(obs, ri)
        if not 240.0 <= setpoint_echo <= 330.0:
            norm = baseline.building_meta_data.get("observation_normalization_metadata", {})
            stats = norm.get("supply_air_temperature_sensor", {})
            mean = float(stats.get("sample_mean", math.nan))
            std = float(stats.get("sample_std", math.nan))
            if not (math.isfinite(mean) and math.isfinite(std) and std > 0.0):
                return None
            setpoint_echo = mean + std * setpoint_echo
        requested = float(air.sum()) / self.AIR_RHO_CP
        if not (
            285.0 <= sat <= 305.0 and 240.0 <= setpoint_echo <= 330.0
            and abs(setpoint_echo - sat) <= 2.0
            and 0.0 <= actual_recirc <= 1.0 and 0.0 <= recirc <= 1.0
            and abs(actual_recirc - recirc) <= 0.01 and 210.0 <= outside <= 330.0
            and requested > 0.0 and 0.85 <= flow / requested <= 1.15
        ):
            return None
        states = [baseline._read_zone(obs, z, baseline.comfort) for z in unit["zones"]]
        if len(states) != len(current) or not states or any(state is None for state in states):
            return None
        observed = np.asarray([state["temperature_k"] for state in states], dtype=float)
        if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(current))):
            return None
        # Any nonnegative area-weighted average lies in the per-zone
        # interval, including when V53 lacks an exact area mapping. Use
        # both sensed and delay-adjusted extremes, with an explicit small
        # temperature uncertainty buffer. This is a forecast, not a sensor.
        return_low = min(float(observed.min()), float(current.min())) - 0.5
        return_high = max(float(observed.max()), float(current.max())) + 0.5
        # Bound actual mixing over both the prior physically reported and
        # proposed recirculation. Using a subtraction floor near zero makes
        # the screen conservative to command quantization.
        fractions = (max(0.0, min(actual_recirc, recirc) - 1e-6),
                     min(1.0, max(actual_recirc, recirc) + 1e-6))
        delivered = [
            min(sat, fraction * returning + (1.0 - fraction) * ambient)
            for fraction in fractions
            for returning in (return_low, return_high)
            for ambient in (outside - 0.5, outside + 0.5)
        ]
        return min(delivered), max(delivered)

    def _v61_forecasts(self, current, idle, gain, memory, air, supply, tank, initial, regular, steps):
        """Frozen-service sensitivity screen; not a calibrated comfort probability."""
        x, free = np.asarray(current), np.asarray(idle)
        out = []
        for step in range(steps):
            valve = initial if step == 0 else regular
            reheat = np.minimum(
                valve * self.WATER * np.maximum(tank - supply, 0.0),
                air * np.maximum(self.DISCHARGE - supply, 0.0),
            )
            x, free = self._advance(x, free, gain, memory, air, air * supply + reheat)
            out.append(x)
        return np.stack(out, axis=1)

    def _v61_exchange(self, current, idle, gain, memory, air, valves, supply_bounds, tank, steps, bounds):
        """Return at most one two-valve transfer, or None without mutating inputs."""
        if len(valves) < 2 or not 310.0 <= tank <= 350.0 or not 1 <= steps <= 3:
            return None
        if not all(np.isfinite(x).all() for x in (current, idle, gain, memory, air, valves)):
            return None
        low, high = bounds
        peak = float(valves.max())
        if peak <= 0.0 or high - low <= 0.6 or np.any(air <= 0.0):
            return None

        # Stress the two changed coils with lower airflow, the coldest
        # credible supply-to-water gap and the highest possible supply.
        # Both must remain linear before and after the exchange. This
        # excludes converting previously capped flow into extra heat.
        supplies = np.asarray(supply_bounds, dtype=float)
        if supplies.shape != (2,) or not (np.all(np.isfinite(supplies)) and 210.0 <= supplies[0] <= supplies[1]):
            return None
        cap_water = self.WATER * max(0.0, 350.0 - supplies[0])
        cap_air = 0.85 * air * max(0.0, self.DISCHARGE - supplies[1])
        safe_valve = cap_air / max(cap_water, 1e-9)
        corners = [
            (s, t, f) for s in supplies for t in (max(310.0, tank - 2.0), 350.0)
            for f in (0.85, 1.15)
        ]
        supply_c, tank_c, air_c = np.asarray(corners).T[:, :, None]
        corner_air = air_c * air

        def forecast(first):
            return self._v61_forecasts(
                current, idle, gain, memory, corner_air, supply_c, tank_c, first, valves, steps
            )

        reference = forecast(valves)
        arrive = reference[:, -1]
        recipients = np.flatnonzero(
            (arrive.max(axis=0) <= low - self.ARRIVAL_MISS_K)
            & (valves > 1e-3) & (valves < np.minimum(safe_valve, peak))
        )
        donors = np.flatnonzero(
            (reference.min(axis=(0, 1)) >= low + self.DONOR_RESERVE_K)
            & (current >= low + self.DONOR_RESERVE_K)
            & (valves > 1e-3) & (valves <= safe_valve)
        )
        # Largest robust cold deficit first. Donors with most remaining
        # reserve first; room index resolves ties deterministically.
        recipients = sorted(recipients, key=lambda i: (arrive[:, i].max(), i))
        donors = sorted(donors, key=lambda i: (-reference[:, :, i].min(), i))
        for cold in recipients:
            for warm in donors:
                shift = min(self.MAX_VALVE_SHIFT, 0.12 * valves[warm], safe_valve[cold] - valves[cold], peak - valves[cold])
                if cold == warm or shift <= 1e-5:
                    continue
                new = valves.copy()
                new[cold] += shift
                new[warm] -= shift
                if new.max() != peak:
                    continue  # preserve the shared pump command, not just valve sum
                if not math.isclose(float(new.sum()), float(valves.sum()), rel_tol=0.0, abs_tol=1e-12):
                    continue
                trial = forecast(new)
                if (trial[:, :, warm].min() >= low + self.DONOR_RESERVE_K
                        and trial[:, :, cold].max() <= high - self.DONOR_RESERVE_K
                        and (trial[:, -1, cold] - arrive[:, cold]).min() >= self.MIN_ARRIVAL_GAIN_K):
                    return new
        return None

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        emergencies = self.decisions.get("emergency_tail_safe", 0)
        base = super().dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete, flush_only=flush_only)
        air, intercept, valves = base
        steps = self._v61_steps_to_open()
        key = id(unit)
        sl = self.slices.get(key)
        if (steps is None or sl is None or key in self._v61_used or flush_only
                or not self.adaptive_recovery or not self.heat_feedback
                or self.response.steps < 4 or self.decisions.get("emergency_tail_safe", 0) != emergencies
                or discrete[unit["run"]] != 1 or not np.any(valves > 0.0)
                or np.any(demand < -0.04) or not 310.0 <= self.ctx_tank <= 350.0):
            return base

        recirc = 0.5 * (float(continuous[unit["recirc"]]) + 1.0)
        sat = 295.0 + 10.0 * float(continuous[unit["supply"]])
        returning = float(np.dot(self.areas[key], current))
        supply = min(sat, recirc * returning + (1.0 - recirc) * outside)
        supply_bounds = self._v61_air_evidence(unit, current, outside, sat, recirc, air)
        if supply_bounds is None:
            return base

        gain, memory = self.response.gain[sl], self.response.memory[sl]
        new = self._v61_exchange(
            current, low - gain * lower, gain, memory, air, valves,
            supply_bounds, self.ctx_tank, steps, self.baseline.comfort,
        )
        if new is None:
            return base
        self._v61_used.add(key)
        self.decisions["v61_arrival_rescue"] = self.decisions.get("v61_arrival_rescue", 0) + 1
        # Keep the original V53 pending-observation convention. Its measured
        # tank correction runs on the next call for the adjusted water split.
        nominal_heat_per_valve = self.WATER * max(0.0, 350.0 - supply)
        return air, intercept + (new - valves) * nominal_heat_per_valve, new


class TransferPolicy(P9Policy):
    """V53 plus optional sensor-screened, fixed-air arrival rescue."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = ArrivalRescueActor(self.actor)
