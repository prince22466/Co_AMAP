class SameServiceActor(AdaptiveBuildingActor):
    """V60: offer one cheaper allocation of V53's existing occupied service.

    Run V53 exactly once. After a normal occupied MPC decision, consider a
    bounded fan-pressure trim with compensating damper openings and an
    optional small outdoor-air increase while on a chiller-controlled supply.
    Mode, supply-temperature command, zone heat requests and shared water
    commands are never rewritten. If equivalent service cannot be shown,
    retain the original arrays. These are modeled guardrails, not a score.
    """

    V60_PRESSURE_TRIM_FRACTION = 0.10
    V60_RECIRC_TRIM = 0.025
    V60_SUPPLY_RESERVE_K = 0.30
    V60_AIR_TOL = 1e-6  # kW/K; covers command quantization, not thermal slack
    V60_MIN_SAVING_KW = 0.01

    def __init__(self, parent, *, same_service=True, **kwargs):
        self.same_service = bool(same_service)
        super().__init__(parent, **kwargs)

    @staticmethod
    def _v60_round_up(value):
        """Encode float32 on the conservative side of a minimum."""
        raw = np.asarray(value, dtype=float)
        quantized = raw.astype(np.float32)
        upward = np.nextafter(quantized, np.float32(np.inf))
        return np.where(quantized.astype(float) < raw, upward, quantized)

    def _v60_alternative(
        self, pressure_cmd, recirc_cmd, supply_cmd, damper_cmd, valves,
        current, weights_area, outside, *, min_pressure, min_damper,
        max_recirc, max_flow, prices,
    ):
        """Return at most one final encoded action, or None without writes."""
        current = np.asarray(current, dtype=float)
        area = np.asarray(weights_area, dtype=float)
        opening = 0.5 * (1.0 + np.asarray(damper_cmd, dtype=float))
        valves = np.asarray(valves, dtype=float)
        if (current.ndim != 1 or not current.size or current.shape != area.shape
                or opening.shape != current.shape or valves.shape != current.shape):
            return None
        if not (np.all(np.isfinite(current)) and np.all(np.isfinite(opening))
                and np.all(np.isfinite(area)) and np.all(np.isfinite(valves))
                and np.all(area >= 0.0) and abs(float(area.sum()) - 1.0) <= 1e-6
                and all(math.isfinite(x) for x in (
                    pressure_cmd, recirc_cmd, supply_cmd, outside, min_pressure,
                    min_damper, max_recirc, max_flow, *prices,
                ))):
            return None
        if not (50.0 <= min_pressure <= 2000.0 and 0.0 <= min_damper <= 1.0
                and 0.0 <= max_recirc < 1.0 and max_flow > 0.0
                and all(-1.0 <= v <= 1.0 for v in (pressure_cmd, recirc_cmd, supply_cmd))
                and all(v > 0.0 for v in prices)
                and np.all((opening >= 0.0) & (opening <= 1.0))
                and np.all((valves >= 0.0) & (valves <= 1.0))):
            return None

        # Use the actually encoded incumbent. Refuse an incumbent outside
        # plausible equipment limits instead of guessing its clipped behavior.
        pressure = 1000.0 * (1.0 + pressure_cmd)
        recirc = 0.5 * (1.0 + recirc_cmd)
        sat = 295.0 + 10.0 * supply_cmd
        if (pressure < min_pressure - 1e-4 or recirc > max_recirc + 1e-7
                or np.any(opening < min_damper - 1e-7)):
            return None
        pressure = max(pressure, min_pressure)
        recirc = min(recirc, max_recirc)
        opening = np.maximum(opening, min_damper)
        air = self.AIR * math.sqrt(pressure / 200.0) * opening

        # Reduce pressure only insofar as the busiest damper can compensate.
        trial_pressure = max(min_pressure, pressure * (1.0 - self.V60_PRESSURE_TRIM_FRACTION),
                             pressure * float(opening.max()) ** 2)
        new_pressure_cmd, new_damper_cmd = pressure_cmd, damper_cmd
        air_new, pressure_new = air, pressure
        if trial_pressure < pressure - 1e-5:
            pcmd = float(self._v60_round_up(trial_pressure / 1000.0 - 1.0))
            pnew = max(1000.0 * (1.0 + pcmd), min_pressure)
            required_opening = opening * math.sqrt(pressure / pnew)
            trial_dampers = self._v60_round_up(2.0 * required_opening - 1.0)
            if np.all((-1.0 <= trial_dampers) & (trial_dampers <= 1.0)):
                dnew = 0.5 * (1.0 + trial_dampers.astype(float))
                anew = self.AIR * math.sqrt(pnew / 200.0) * dnew
                if (pnew < pressure and np.all(dnew >= min_damper)
                        and np.all(anew >= air - 1e-12)
                        and np.all(np.abs(anew - air) <= self.V60_AIR_TOL)):
                    new_pressure_cmd, new_damper_cmd = pcmd, trial_dampers
                    air_new, pressure_new = anew, pnew

        # Bracket both V53 return-air corners and all current VAV temperatures.
        # Extra outside air is legal only where the chiller can still achieve
        # the same supply in both corners; never make a free-cooling step colder.
        returning = float(area @ current)
        returns = np.array([min(float(current.min()), returning - 0.25),
                            max(float(current.max()), returning + 0.25)])
        new_recirc_cmd, recirc_new = recirc_cmd, recirc
        gap = returns[0] - outside
        if gap > 0.0:
            floor_recirc = (sat + self.V60_SUPPLY_RESERVE_K - outside) / gap
            trial_recirc = max(0.0, recirc - self.V60_RECIRC_TRIM, floor_recirc)
            fan_per_flow = pressure_new / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
            # If lower recirculation is uneconomical even at the better
            # pressure, keep the incumbent mixing command.
            if trial_recirc < recirc - 1e-6 and gap / self.COOL_COP > fan_per_flow:
                rcmd = float(self._v60_round_up(2.0 * trial_recirc - 1.0))
                rnew = 0.5 * (1.0 + rcmd)
                if 0.0 <= rnew < recirc and outside + rnew * gap >= sat + self.V60_SUPPLY_RESERVE_K - 1e-9:
                    new_recirc_cmd, recirc_new = rcmd, rnew

        if np.sum(air_new) / self.AIR_RHO_CP > max_flow + 1e-9:
            return None
        if np.any(air_new * (1.0 - recirc_new) < air * (1.0 - recirc) - 1e-12):
            return None
        mixed = outside + recirc * (returns - outside)
        mixed_new = outside + recirc_new * (returns - outside)
        supply = np.minimum(sat, mixed)
        if not np.array_equal(supply, np.minimum(sat, mixed_new)):
            return None

        # Same flow and supply retain reheat with unchanged valve commands,
        # regardless of tank temperature. Bound the possible tiny extra heat
        # from rounding the airflow upward at the discharge-temperature cap.
        cap_gap = max(0.0, self.DISCHARGE - float(supply.min()))
        rounding_heat_kw = float(np.sum(np.maximum(0.0, air_new - air)[valves > 0.0])) * cap_gap
        fan_old = float(air.sum()) * pressure * (2.0 - recirc) / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        fan_new = float(air_new.sum()) * pressure_new * (2.0 - recirc_new) / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        chill_old = float(air.sum()) * np.maximum(0.0, mixed - supply) / self.COOL_COP
        chill_new = float(air_new.sum()) * np.maximum(0.0, mixed_new - supply) / self.COOL_COP
        electric_saved = float(np.min(fan_old + chill_old - fan_new - chill_new))
        price, carbon = prices
        # Bound both gas-boiler and electric heat-pump cost for any rounding
        # heat. One unit of input per unit of extra heat is the ASHP bound.
        gas_input_upper = 2.0 * rounding_heat_kw
        if (electric_saved <= self.V60_MIN_SAVING_KW + rounding_heat_kw
                or electric_saved * price <= gas_input_upper * self.GAS_PRICE_USD_KWH
                or electric_saved * carbon <= gas_input_upper * self.GAS_CARBON_KG_KWH):
            return None
        return new_pressure_cmd, new_recirc_cmd, new_damper_cmd

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        eligible = (self.same_service and not flush_only and self.mpc_enabled
                    and self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
                    and id(unit) in self.slices)
        count = sum(self.decisions.values()) if eligible else 0
        emergency = self.decisions.get("emergency_tail_safe", 0) if eligible else 0
        extreme = self.decisions.get("fallback_extreme", 0) if eligible else 0
        incumbent = super().dispatch(
            unit, outside, current, demand, lower, low, high,
            continuous, discrete, flush_only=flush_only,
        )
        if (not eligible or not discrete[unit["run"]]
                or sum(self.decisions.values()) != count + 1
                or self.decisions.get("emergency_tail_safe", 0) != emergency
                or self.decisions.get("fallback_extreme", 0) != extreme):
            return incumbent

        limits = self.hvac_id
        if limits is None or not math.isfinite(self.ctx_hod):
            return incumbent
        hour = int(self.ctx_hod)
        if not 0 <= hour < 24:
            return incumbent
        tariff = self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE
        prices = (float(tariff[hour]) / 100.0, float(self.GRID_CARBON[hour]) / 1000.0)
        damper_indices = [zone["damper"] for zone in unit["zones"]]
        alt = self._v60_alternative(
            float(continuous[unit["pressure"]]), float(continuous[unit["recirc"]]),
            float(continuous[unit["supply"]]), continuous[damper_indices], incumbent[2],
            current, self.areas[id(unit)], outside,
            min_pressure=limits.min_pressure_pa, min_damper=limits.min_damper,
            max_recirc=limits.max_recirc,
            max_flow=limits.get_ahu_max_flow(self._cur_ahu_idx, emergency=False),
            prices=prices,
        )
        if alt is not None:
            pressure_cmd, recirc_cmd, damper_cmd = alt
            continuous[unit["pressure"]] = pressure_cmd
            continuous[unit["recirc"]] = recirc_cmd
            continuous[damper_indices] = damper_cmd
            self.decisions["v60_same_service"] = self.decisions.get("v60_same_service", 0) + 1
        # The original modeled airflow and intercept remain correct apart
        # from encoded rounding bounded above; preserve V53's heat feedback.
        return incumbent


class TransferPolicy(P9Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = SameServiceActor(self.actor)
