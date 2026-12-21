# V62 overlay: keep V53's commands and dispatch, audit heat delivery before ranking.
class TankAwareHeatingActor(AdaptiveBuildingActor):
    """Use matched cold-tank forecasts only for normal occupied heating."""

    tank_aware_enabled = True
    # Compare measured-tank scenarios in model units, not meter or leaderboard units.
    MIN_SAVING_FRAC = 0.005
    MIN_UNDELIVERED_KW = 0.10
    EPS = 1e-8

    def _v62_tank_path(self):
        """Four matched corners: two inlet/drift corners by two tank paths."""
        tank, plant = self.ctx_tank, self.hvac_id
        if not (
            self.adaptive_hvac and plant is not None
            and self.instant_boiler is False
            and math.isfinite(tank) and 310.0 <= tank <= 345.0
            and plant.rate_obs_count >= 3
            and math.isfinite(plant.boiler_heat_rate)
            and math.isfinite(plant.boiler_cool_rate)
        ):
            return None
        time = np.arange(self.horizon, dtype=float)
        # A loaded tank can fail to warm. This is a conservative envelope,
        # not a certified physical bound; no change to the boiler command.
        cooling = float(np.clip(plant.boiler_cool_rate, 0.10, 1.0))
        heating = float(np.clip(0.50 * plant.boiler_heat_rate, 0.0, 2.0))
        cold = np.maximum(305.0, tank - cooling * np.minimum(time + 1.0, 3.0))
        warming = np.minimum(350.0, tank + heating * time)
        return np.column_stack((cold, cold, warming, warming))

    def _v62_incumbent(self, scores):
        idx = int(np.argmin(scores))
        if idx and (
            not math.isfinite(float(scores[idx]))
            or scores[idx] >= scores[0] * (1.0 - self.min_gain_frac) - self.EPS
        ):
            return 0
        return idx

    def _v62_forecast(
        self, tank_path, run0, sat0, recirc0, peak0, air0, valve0, outside,
        area, current, idle, gain, mem, real_low, real_high, inner_low,
        inner_high, safe_margin, vacant,
    ):
        """V53 continuation control with tank-limited coil heat and separate ledgers."""
        n, width = len(run0), len(current)
        run, sat, recirc, peak = (
            np.repeat(p, 4) for p in (run0, sat0, recirc0, peak0)
        )
        air, valve = (np.repeat(p, 4, axis=0) for p in (air0, valve0))
        x = np.broadcast_to(current, (4 * n, width)).copy()
        free = np.broadcast_to(idle, x.shape).copy()
        supply_corner = np.tile((-0.25, 0.25, -0.25, 0.25), n)
        drift_corner = np.tile((-0.02, 0.02, -0.02, 0.02), n)[:, None]
        limits = self._running_limits()
        max_recirc = min(0.70, limits.max_recirc) if limits else 0.70
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
        flow_cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx, emergency=False)
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)
        safe_lo = np.where(vacant, real_low - self.vacant_widen_k, real_low + safe_margin)
        safe_hi = np.where(vacant, real_high + self.vacant_widen_k, real_high - safe_margin)
        valid = np.ones(4 * n, dtype=bool)
        energy = np.zeros(4 * n)
        carbon = np.zeros(4 * n)
        deficits = []
        first_undelivered = None

        for h, temperatures in enumerate(tank_path):
            tank = np.tile(temperatures, n)[:, None]
            hours = (self.ctx_hod + h / 12.0) % 24.0
            if self.tou_enabled and math.isfinite(hours):
                prices = self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE
                price = float(prices[int(hours)]) / 100.0
                grid = float(self.GRID_CARBON[int(hours)]) / 1000.0
            else:
                price, grid = 0.18, 0.096

            if h:
                lower = (inner_low - free) / gain
                upper = (inner_high - free) / gain
                demand = np.clip(0.0, lower, upper)
                run = np.max(np.abs(demand), axis=1) >= 0.06
                if self.coast_enabled:
                    run &= ~np.all((free >= safe_lo) & (free <= safe_hi), axis=1)
                returning = x @ area
                cooling = (demand.min(axis=1) < -0.04) & (demand.max(axis=1) < 0.15)
                sat = np.where(cooling, 285.0, 305.0)
                recirc = np.where(
                    cooling & (outside < returning - 1.0),
                    np.clip((285.0 - outside) / np.maximum(0.5, returning - outside), 0.0, max_recirc),
                    max_recirc,
                )
                sup = np.minimum(sat, recirc * returning + (1.0 - recirc) * outside)[:, None]
                warm_flow = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, inner_low))
                cool_flow = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(x, inner_high) - sup)
                flow = np.minimum(1.60, np.maximum(warm_flow, cool_flow) / self.AIR)
                peak = np.maximum(min_peak, flow.max(axis=1))
                air = self.AIR * peak[:, None] * np.maximum(min_damper, flow / peak[:, None])
                air[~run] = 0.0
                reheat = np.clip(lower - air * (sup - inner_low), 0.0, air * (self.DISCHARGE - sup))
                # Continuation can compensate for limited water, bounded by valve capacity.
                valve = np.minimum(1.0, reheat / (self.WATER * np.maximum(1.0, tank - sup)))
                valve[~run] = 0.0

            mixed = recirc * (x @ area + supply_corner) + (1.0 - recirc) * outside
            supply = np.minimum(sat, mixed)[:, None]
            discharge_cap = air * np.maximum(0.0, self.DISCHARGE - supply)
            reheat = np.minimum(valve * self.WATER * np.maximum(0.0, tank - supply), discharge_cap)
            if h == 0:
                nominal = np.minimum(
                    valve * self.WATER * np.maximum(0.0, 350.0 - supply), discharge_cap
                )
                first_undelivered = (nominal - reheat).sum(axis=1).reshape(n, 4)
            x, free = self._advance(
                x, free + drift_corner if h == 0 else free,
                gain[None, :], mem[None, :], air, air * supply + reheat,
            )
            # Protect every room in the physical comfort band even if vacancy is inferred.
            dev = np.maximum(0.0, np.maximum(real_low - x, x - real_high))
            deficits.append(dev.reshape(n, 4, width))
            air_sum = air.sum(axis=1)
            valid &= air_sum <= flow_cap * self.AIR_RHO_CP + self.EPS
            fan = air_sum * fan_coeff * peak ** 2 * (2.0 - recirc)
            cooling_kw = air_sum * np.maximum(0.0, mixed - supply[:, 0]) / self.COOL_COP
            pump = pump_coeff * valve.sum(axis=1) * valve.max(axis=1) ** 2
            elec = fan + cooling_kw + pump
            heat = reheat.sum(axis=1)
            # Same model prices for matched alternatives; no assertion about actual kWh.
            energy += elec * price + heat * self.GAS_PRICE_USD_KWH
            carbon += elec * grid + heat * self.GAS_CARBON_KG_KWH

        # Do not export heating debt at horizon end on the likely occupied band.
        terminal_shortfall = np.maximum(0.0, inner_low - np.minimum(x, free)).reshape(n, 4, width)
        return (
            energy.reshape(n, 4), carbon.reshape(n, 4),
            np.stack(deficits, axis=2), terminal_shortfall,
            first_undelivered, valid.reshape(n, 4).all(axis=1),
        )

    def _rollout_score(
        self, run0, sat0, recirc0, peak0, air0, valve0, outside, weights_area,
        current, idle, gain, mem, real_low, real_high, inner_low, inner_high,
        safe_margin, vacant, w_elec, w_gas, occ, term_elec, term_gas, term_scale,
    ):
        original = super()._rollout_score(
            run0, sat0, recirc0, peak0, air0, valve0, outside, weights_area,
            current, idle, gain, mem, real_low, real_high, inner_low, inner_high,
            safe_margin, vacant, w_elec, w_gas, occ, term_elec, term_gas, term_scale,
        )
        if not (
            self.tank_aware_enabled and self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
            and math.isfinite(self.ctx_people) and self.ctx_people > 0.0
            and np.all(occ) and self._cur_ahu_idx is not None
            and self.hvac_id is not None and not self.hvac_id.is_ashp
            and np.any((inner_low - idle > 0.02) & ~vacant)
            and not np.any(idle - inner_high > 0.02)
        ):
            return original
        tank_path = self._v62_tank_path()
        if tank_path is None:
            return original
        incumbent = self._v62_incumbent(original)
        if not (run0[incumbent] and np.isfinite(original[incumbent]) and np.any(valve0[incumbent] > 1e-4)):
            return original
        outside_air = air0 * (1.0 - recirc0[:, None])
        # Only existing running/heating choices with no modeled fresh-air reduction.
        eligible = run0 & np.isfinite(original) & np.any(valve0 > 1e-4, axis=1)
        eligible &= np.all(outside_air >= outside_air[incumbent] - self.EPS, axis=1)
        eligible &= peak0 <= math.sqrt(10.0) + self.EPS
        if np.count_nonzero(eligible) < 2:
            return original
        energy, carbon, dev, terminal, missing_heat, valid = self._v62_forecast(
            tank_path, run0, sat0, recirc0, peak0, air0, valve0, outside, weights_area,
            current, idle, gain, mem, real_low, real_high, inner_low, inner_high,
            safe_margin, vacant,
        )
        if not (
            valid[incumbent]
            and np.all(np.isfinite(energy[incumbent]))
            and np.all(np.isfinite(carbon[incumbent]))
            and np.all(missing_heat[incumbent] >= self.MIN_UNDELIVERED_KW)
        ):
            return original
        frac = 1.0 - self.MIN_SAVING_FRAC
        winners = eligible & valid
        winners &= np.all(energy < frac * energy[incumbent] - self.EPS, axis=1)
        winners &= np.all(carbon < frac * carbon[incumbent] - self.EPS, axis=1)
        winners &= np.all(dev <= dev[incumbent] + self.EPS, axis=(1, 2, 3))
        winners &= np.all(terminal <= terminal[incumbent] + self.EPS, axis=(1, 2))
        if not np.any(winners):
            return original
        # Nominate the best admissible nominal candidate through the stock selector.
        # These are selector scores, not a claim that the nominal V53 loss is lower.
        # Keep the protected candidate-0 threshold and existing emissions/command logic.
        loss_ratio = np.maximum(
            energy / np.maximum(energy[incumbent], self.EPS),
            carbon / np.maximum(carbon[incumbent], self.EPS),
        ).max(axis=1)
        chosen = int(np.argmin(np.where(winners, loss_ratio, np.inf)))
        scores = np.full_like(original, np.inf)
        scores[0] = 1.0
        scores[chosen] = float(loss_ratio[chosen])
        if self._v62_incumbent(scores) != chosen:
            return original
        self.decisions["v62_cold_tank_rerank"] = self.decisions.get("v62_cold_tank_rerank", 0) + 1
        return scores


class TransferPolicy(P9Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = TankAwareHeatingActor(self.actor)
