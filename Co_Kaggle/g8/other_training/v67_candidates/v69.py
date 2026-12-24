# V69: retain V67's normal MPC horizon, then refine at most one first action
# against the other air handlers' ACTUAL concurrent valve plans. Emergency,
# flush and fallback actions never enter the candidate set.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def apply(self, baseline, obs, nominal):
        self._v69_plans = []
        return super().apply(baseline, obs, nominal)

    def _v69_record(self, unit, sl, winner, costs, run, sat, recirc, peak,
                    dampers, air, valves, current, idle, gain, outside, area, low, high):
        if not (self.instant_boiler is False and self.hvac_id is not None
                and not self.hvac_id.is_ashp and self.hvac_id.rate_obs_count >= 3
                and np.isfinite(self.ctx_tank) and 310.0 <= self.ctx_tank < 349.5
                and self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
                and self.ctx_people > 0 and np.isfinite(self.ctx_people)
                and np.isfinite(costs[winner])):
            return
        self._v69_plans.append((unit, sl, winner, costs, run, sat, recirc, peak,
                                dampers, air, valves, current, idle, gain, outside,
                                area, low, high))

    @staticmethod
    def _v69_pump_kw(global_peak, global_sum):
        # V67 issues pressure = 20 * peak² bar and valve position = raw / peak.
        # With the inherited zero-header-resistance model, actual flow is
        # proportional to the sum of raw valve requests, NOT local peak × sum.
        c = 0.108 * math.sqrt(20.0) / 3600.0 * 2000.0 / 0.98
        return c * global_sum * np.maximum(0.001, global_peak) ** 2

    def _v69_heat(self, air, valve, supply, tank):
        # kW: cap by BOTH water capacity and achievable air discharge temperature.
        # Mixed/supply temperatures on this path cannot exceed the tank (>=310 K).
        heat = np.minimum(valve * self.WATER * np.maximum(0.0, tank - supply),
                          air * np.maximum(0.0, np.minimum(tank, self.DISCHARGE) - supply))
        # Both plans keep the whole-building boiler commanded to 350 K and running.
        # Storage and shell terms are common. The variable flow term must lift
        # return water to its COMMANDED temperature, not merely the lagged tank.
        billed = heat + valve * self.WATER * (350.0 - tank)
        return heat, billed

    def _v69_peak_extra_gas(self, air, valve, supply, tank_now, tank_next, old):
        """Max trial-minus-incumbent gas proxy over the whole modeled tank bracket."""
        # The gas proxy is piecewise linear in this supported heating range.
        # Its difference can peak between endpoints when either coil saturates.
        capacity = self.WATER * valve
        limit = air * np.maximum(0., self.DISCHARGE - supply)
        knees = supply + np.divide(limit, capacity, out=np.zeros_like(limit),
                                   where=capacity > 0)
        reference_knees = np.broadcast_to(knees[old], knees.shape)
        bounds = np.broadcast_to(np.array([tank_now, tank_next]), (len(air), 2))
        points = np.clip(np.concatenate((bounds, knees, reference_knees), axis=1),
                         tank_now, tank_next)[..., None]
        _, candidate = self._v69_heat(air[:, None, :], valve[:, None, :],
                                      supply[:, None, :], points)
        _, reference = self._v69_heat(air[old], valve[old], supply[old], points)
        return (candidate.sum(axis=-1) - reference.sum(axis=-1)).max(axis=1)

    def _v69_joint_first_step(self, joint_air, joint_intercept, joint_valves, continuous):
        if not self._v69_plans:
            return
        # Frozen plan comparison, not a simultaneous sequence of greedy edits.
        chosen = None
        best_gain = 0.0
        tank_now = float(self.ctx_tank)
        tank_next = self.hvac_id.estimate_next_tank(tank_now, False)
        EPS = 1e-9
        for plan in self._v69_plans:
            (unit, sl, old, scores, run, sat, recirc, peak, dampers, air, valve,
             current, idle, gain, outside, area, low, high) = plan
            if (not np.array_equal(joint_valves[sl], valve[old])
                    or not np.array_equal(joint_air[sl], air[old])):
                continue
            # The stored horizon cost remains a guard, not a cold-tank meter estimate.
            valid = run & np.isfinite(scores) & (scores <= scores[old] + .01 * abs(scores[old]) + EPS)
            valid &= valve.max(axis=1) > 0  # common firing state, exactly the same 350 K setpoint
            outside_air = air * (1.0 - recirc[:, None])
            valid &= np.all(outside_air >= outside_air[old] - EPS, axis=1)
            other = np.concatenate((joint_valves[:sl.start], joint_valves[sl.stop:]))
            p = np.maximum(float(other.max()) if other.size else 0., valve.max(axis=1))
            s = float(other.sum()) + valve.sum(axis=1)
            # Do not raise building pressure or total commanded water flow.
            valid &= (p <= p[old] + EPS) & (s <= s[old] + EPS)
            if np.count_nonzero(valid) < 2:
                continue
            self.decisions['v69_joint_screen'] = self.decisions.get('v69_joint_screen', 0) + 1
            pump = self._v69_pump_kw(p, s)
            fan = air.sum(axis=1) * (200. / (1000. * self.FAN_EFF * self.AIR_RHO_CP)) * peak**2 * (2. - recirc)
            merit = np.full(len(run), np.inf)
            returning = float(current @ area)
            for shift in (-0.25, 0.25):
                mixed = recirc * (returning + shift) + (1. - recirc) * outside
                supply = np.minimum(sat, mixed)[:, None]
                electric = pump + fan + air.sum(axis=1) * np.maximum(0., mixed - supply[:, 0]) / self.COOL_COP
                valid &= electric <= electric[old] + EPS
                if np.count_nonzero(valid) < 2:
                    break
                candidates = np.flatnonzero(valid)
                incumbent = int(np.searchsorted(candidates, old))
                if incumbent >= len(candidates) or candidates[incumbent] != old:
                    valid[:] = False
                    break
                valid[candidates] &= self._v69_peak_extra_gas(
                    air[candidates], valve[candidates], supply[candidates],
                    tank_now, tank_next, incumbent,
                ) <= EPS
                for tank in (tank_now, tank_next):
                    heat, bill = self._v69_heat(air, valve, supply, tank)
                    gas = bill.sum(axis=1)
                    valid &= gas <= gas[old] + EPS
                    for drift in (-.02, .02):
                        next_room = (idle + drift + gain * (air * supply + heat)) / (1. + gain * air)
                        dev = np.maximum(0., np.maximum(low - next_room, next_room - high))
                        valid &= np.all(dev <= dev[old] + EPS, axis=1)
                        # Protect cold rooms near the band, not just already-violating rooms.
                        at_risk = next_room[old] < low + 0.25
                        if np.any(at_risk):
                            valid &= np.all(next_room[:, at_risk] >= next_room[old, at_risk] - EPS, axis=1)
                        # Average fractional plant savings, worst over scenarios;
                        # both components already individually non-increasing.
                        savings = .5 * ((gas[old] - gas) / max(1., gas[old])
                                       + (electric[old] - electric) / max(1., electric[old]))
                        merit = np.minimum(merit, savings)
            # Require a measurable saving under every paired corner.
            merit = np.where(valid & (merit >= .002), merit, -np.inf)
            j = int(np.argmax(merit))
            if merit[j] > best_gain:
                best_gain = float(merit[j])
                chosen = (unit, sl, j, sat, recirc, peak, dampers, air, valve, outside, returning)
        if chosen is None:
            return
        unit, sl, j, sat, recirc, peak, dampers, air, valve, outside, returning = chosen
        continuous[unit['pressure']] = np.clip(.2 * peak[j]**2 - 1., -1., 1.)
        continuous[unit['supply']] = np.clip((sat[j] - 295.) / 10., -1., 1.)
        continuous[unit['recirc']] = np.clip(2. * recirc[j] - 1., -1., 1.)
        for zone, opening in zip(unit['zones'], dampers[j]):
            continuous[zone['damper']] = np.clip(2. * opening - 1., -1., 1.)
        joint_air[sl], joint_valves[sl] = air[j], valve[j]
        supply = min(sat[j], recirc[j] * returning + (1. - recirc[j]) * outside)
        # Keep the existing nominal pending-heat bookkeeping contract. V67
        # reconciles this estimate with the next observed tank separately.
        nominal_heat, _ = self._v69_heat(air[j], valve[j], supply, 350.)
        joint_intercept[sl] = air[j] * supply + nominal_heat
        self.decisions['v69_joint_rerank'] = self.decisions.get('v69_joint_rerank', 0) + 1
