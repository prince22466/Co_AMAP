class SameServiceActor(AdaptiveBuildingActor):
    """V60: offer one cheaper allocation of V53's existing occupied service.

    Run V53 exactly once. After a normal occupied MPC decision, consider a
    bounded fan-pressure trim with compensating damper openings.
    Mode, recirculation, supply temperature, zone heat requests and shared water
    commands are never rewritten. If equivalent service cannot be shown,
    retain the original arrays. These are modeled guardrails, not a score.
    """

    V60_PRESSURE_TRIM_FRACTION = 0.10
    V60_AIR_TOL = 1e-6  # kW/K; covers command quantization, not thermal slack
    V60_MIN_SAVING_KW = 0.01

    def __init__(self, parent, *, same_service=True, **kwargs):
        self.same_service = bool(same_service)
        super().__init__(parent, **kwargs)

    def reset(self):
        super().reset()
        self._v60_pressure_upper = {}

    def apply(self, baseline, obs, nominal):
        self._v60_observation = obs
        try:
            return super().apply(baseline, obs, nominal)
        finally:
            self._v60_observation = None

    def _v60_pressure_floor(self, unit):
        """Conservative upper bound on the AHU's actual running pressure floor."""
        meta = getattr(self.baseline, "building_meta_data", {})
        try:
            declared = float(meta.get("min_static_pressure", float("nan")))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(declared) or not 50.0 <= declared <= 2000.0:
            declared = None
        obs = getattr(self, "_v60_observation", None)
        if obs is not None and self._cur_ahu_idx is not None:
            outdoor_suffix = "outside_air_temperature_sensor"
            names = [
                name for name, index in self.baseline.fields.items()
                if isinstance(name, str) and name.startswith("ahs_")
                and name.endswith(outdoor_suffix) and index == unit.get("outdoor")
            ]
            pressure_name = (names[0][:-len(outdoor_suffix)] + "supply_air_static_pressure_sensor"
                             if len(names) == 1 else None)
            i = self.baseline.fields.get(pressure_name) if pressure_name is not None else None
            if i is not None:
                # The stock simulator's sensor reports actual static pressure,
                # zero when off and max(command, floor) whenever running.
                # A nonzero observed pressure is therefore an upper bound.
                sensed = self.baseline._value(obs, i)
                stats = meta.get("observation_normalization_metadata", {}).get(pressure_name[4:])
                if stats is not None:
                    try:
                        mean, std = float(stats["sample_mean"]), float(stats["sample_std"])
                    except (KeyError, TypeError, ValueError):
                        return None
                    if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
                        return None
                    sensed = mean + std * sensed
                if math.isfinite(sensed) and 50.0 <= sensed <= 2000.0:
                    previous = self._v60_pressure_upper.get(self._cur_ahu_idx, math.inf)
                    self._v60_pressure_upper[self._cur_ahu_idx] = min(previous, sensed + 0.001)
        observed = self._v60_pressure_upper.get(self._cur_ahu_idx)
        if declared is not None:
            return declared
        return observed

    @staticmethod
    def _v60_round_up(value):
        """Encode float32 on the conservative side of a minimum."""
        raw = np.asarray(value, dtype=float)
        quantized = raw.astype(np.float32)
        upward = np.nextafter(quantized, np.float32(np.inf))
        return np.where(quantized.astype(float) < raw, upward, quantized)

    def _v60_alternative(
        self, pressure_cmd, recirc_cmd, supply_cmd, damper_cmd, valves,
        current, weights_area, outside, *, incumbent_air, min_pressure, min_damper,
        max_recirc, max_flow, prices,
    ):
        """Return at most one final encoded action, or None without writes."""
        current = np.asarray(current, dtype=float)
        area = np.asarray(weights_area, dtype=float)
        opening = 0.5 * (1.0 + np.asarray(damper_cmd, dtype=float))
        valves = np.asarray(valves, dtype=float)
        incumbent_air = np.asarray(incumbent_air, dtype=float)
        if (current.ndim != 1 or not current.size or current.shape != area.shape
                or opening.shape != current.shape or valves.shape != current.shape
                or incumbent_air.shape != current.shape):
            return None
        if not (np.all(np.isfinite(current)) and np.all(np.isfinite(opening))
                and np.all(np.isfinite(area)) and np.all(np.isfinite(valves))
                and np.all(np.isfinite(incumbent_air))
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

        # If V53's own incumbent delivery disagrees with the decoded
        # command, its flow cannot be used to protect room service.
        if not np.allclose(air, incumbent_air, rtol=0.0, atol=self.V60_AIR_TOL):
            return None

        # Reduce pressure only insofar as the busiest damper can compensate.
        trial_pressure = max(min_pressure, pressure * (1.0 - self.V60_PRESSURE_TRIM_FRACTION),
                             pressure * float(opening.max()) ** 2)
        if trial_pressure >= pressure - 1e-5:
            return None
        pcmd = float(self._v60_round_up(trial_pressure / 1000.0 - 1.0))
        pnew = max(1000.0 * (1.0 + pcmd), min_pressure)
        required_opening = opening * math.sqrt(pressure / pnew)
        trial_dampers = self._v60_round_up(2.0 * required_opening - 1.0)
        if not np.all((-1.0 <= trial_dampers) & (trial_dampers <= 1.0)):
            return None
        dnew = 0.5 * (1.0 + trial_dampers.astype(float))
        air_new = self.AIR * math.sqrt(pnew / 200.0) * dnew
        if not (pnew < pressure and np.all(dnew >= min_damper)
                and np.all(air_new >= air - 1e-12)
                and np.all(np.abs(air_new - air) <= self.V60_AIR_TOL)
                and np.sum(air_new) / self.AIR_RHO_CP <= max_flow + 1e-9):
            return None

        # Keep recirculation and SAT identical. The V53 predicted room
        # temperatures are not guaranteed bounds on the simulator's actual
        # return air, so changing mixing can silently change thermal service.
        returning = float(area @ current)
        returns = np.array([min(float(current.min()), returning - 0.25),
                            max(float(current.max()), returning + 0.25)])
        mixed = outside + recirc * (returns - outside)
        supply = np.minimum(sat, mixed)

        # Same flow and supply retain reheat with unchanged valve commands,
        # regardless of tank temperature. Bound the possible tiny extra heat
        # from rounding the airflow upward at the discharge-temperature cap.
        cap_gap = max(0.0, self.DISCHARGE - float(supply.min()))
        rounding_heat_kw = float(np.sum(np.maximum(0.0, air_new - air)[valves > 0.0])) * cap_gap
        fan_old = float(air.sum()) * pressure * (2.0 - recirc) / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        fan_new = float(air_new.sum()) * pnew * (2.0 - recirc) / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        chill_old = float(air.sum()) * np.maximum(0.0, mixed - supply) / self.COOL_COP
        chill_new = float(air_new.sum()) * np.maximum(0.0, mixed - supply) / self.COOL_COP
        electric_saved = float(np.min(fan_old + chill_old - fan_new - chill_new))
        price, carbon = prices
        # Bound both gas-boiler and electric heat-pump cost for any rounding
        # heat. One unit of input per unit of extra heat is the ASHP bound.
        gas_input_upper = 2.0 * rounding_heat_kw
        if (electric_saved <= self.V60_MIN_SAVING_KW + rounding_heat_kw
                or electric_saved * price <= gas_input_upper * self.GAS_PRICE_USD_KWH
                or electric_saved * carbon <= gas_input_upper * self.GAS_CARBON_KG_KWH):
            return None
        return pcmd, trial_dampers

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
        minimum_pressure = self._v60_pressure_floor(unit)
        if minimum_pressure is None:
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
            incumbent_air=incumbent[0],
            min_pressure=max(minimum_pressure, limits.min_pressure_pa), min_damper=limits.min_damper,
            max_recirc=limits.max_recirc,
            max_flow=limits.get_ahu_max_flow(self._cur_ahu_idx, emergency=False),
            prices=prices,
        )
        if alt is not None:
            pressure_cmd, damper_cmd = alt
            continuous[unit["pressure"]] = pressure_cmd
            continuous[damper_indices] = damper_cmd
            self.decisions["v60_same_service"] = self.decisions.get("v60_same_service", 0) + 1
        # The original modeled airflow and intercept remain correct apart
        # from encoded rounding bounded above; preserve V53's heat feedback.
        return incumbent


class TransferPolicy(P9Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = SameServiceActor(self.actor)
