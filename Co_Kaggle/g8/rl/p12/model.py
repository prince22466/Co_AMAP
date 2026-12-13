"""Prefer warmer cooling supply only when it dominates the P10 action."""

import numpy as np

from ..p10.model import PredictiveActor


class ParetoActor(PredictiveActor):
    """Keep the P10 hot-water setpoint; avoid creating unnecessary reheat."""

    SAT_CHOICES = (287.0, 289.0, 291.0, 293.0)

    def reset(self):
        super().reset()
        self.by_ahu = {}
        self.accepted = 0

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

    def initial_gain(self, baseline, zones):
        if not self.by_ahu:
            areas = self.room_areas(baseline, zones)
            start = 0
            for unit in baseline.ahus:
                stop = start + len(unit["zones"])
                sl = slice(start, stop)
                self.by_ahu[id(unit)] = (sl, None if areas is None else areas[sl])
                start = stop
            # This is P10's original gain prior; reuse the map lookup.
            if areas is not None:
                return np.clip(46.0 / (0.04 * areas + 8.0), 0.12, 1.3)
        return np.full(len(zones), 0.39)

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air0, intercept0, valve0 = super().dispatch(
            unit, outside, current, demand, lower, low, high, continuous, discrete
        )
        if demand.min() >= -0.04 or id(unit) not in self.by_ahu:
            return air0, intercept0, valve0
        sl, areas = self.by_ahu[id(unit)]
        gain = self.response.gain[sl]
        returning = float(np.average(current, weights=areas))
        idle = low - gain * lower
        return_error = 0.25 if areas is not None else 0.50
        returnings = returning + np.array([-return_error, 0.0, return_error])
        recirc0 = 0.5 * (1.0 + float(continuous[unit["recirc"]]))
        mixed0 = outside + recirc0 * (returnings - outside)
        base_sat = 295.0 + 10.0 * float(continuous[unit["supply"]])
        supply0 = np.minimum(base_sat, mixed0)
        coil0 = air0.sum() * (mixed0 - supply0)
        _, loss0, reheat0, _ = self.predicted(supply0, air0, valve0, idle, gain, low, high)
        if demand.max() >= 0.15:
            mixed = self.mixed_load(mixed0, supply0, demand, lower, low, high, idle, gain, loss0)
            if mixed is None:
                return air0, intercept0, valve0
            setpoint, peak, damper, air, intercept, valve = mixed
            continuous[unit["pressure"]] = 0.2 * peak**2 - 1.0
            continuous[unit["supply"]] = (setpoint - 295.0) / 10.0
            for zone, opening in zip(unit["zones"], damper):
                continuous[zone["damper"]] = 2.0 * opening - 1.0
            self.accepted += 1
            return air, intercept, valve
        best, best_score = None, 0.0
        for setpoint in self.SAT_CHOICES:
            # Do not cut the amount of outside air relative to the P10 decision.
            # A fixed fraction also avoids crediting lower ventilation as a win.
            supply = np.minimum(setpoint, mixed0)
            s = supply[1]
            if s < supply0[1] + 0.15:
                continue
            # Keep airflow, fan pressure and ventilation unchanged. Warming
            # is useful only when the existing flow has cooling headroom.
            air = air0
            coil = air.sum() * (mixed0 - supply)
            if np.any(coil > coil0 + 1e-6):
                continue
            capacity = self.WATER * (350.0 - s)
            heat_request = np.clip(lower - air * (s - low), 0.0, air * (self.DISCHARGE - s))
            valve = np.minimum(1.0, heat_request / capacity)
            if np.any(valve > valve0 + 1e-8):
                continue
            _, loss, reheat, intercept = self.predicted(supply, air, valve, idle, gain, low, high)
            if np.any(loss > loss0 + 0.02) or np.any(reheat > reheat0 + 1e-6):
                continue
            # Rank only Pareto improvements. No credit for the gas meter or
            # for reducing ventilation; coefficients only break tradeoff-free ties.
            score = (
                max(0.0, float(coil0[1] - coil[1])) / 3.5
                + float(np.sum(reheat0[1] - reheat[1]))
            )
            if score > max(best_score, 0.02):
                best = (setpoint, air, intercept[1], valve)
                best_score = score
        if best is None:
            return air0, intercept0, valve0
        setpoint, air, intercept, valve = best
        continuous[unit["supply"]] = (setpoint - 295.0) / 10.0
        self.accepted += 1
        return air, intercept, valve


    def predicted(self, supply, air, valve, idle, gain, low, high):
        supply = supply[:, None]
        reheat = np.minimum(
            self.WATER * (350.0 - supply) * valve,
            air * (self.DISCHARGE - supply),
        )
        intercept = air * supply + reheat
        next_temp = (idle + gain * intercept) / (1.0 + gain * air)
        loss = np.maximum(0.0, np.maximum(low - next_temp, next_temp - high))
        return next_temp, loss, reheat, intercept

    def mixed_load(self, mixed, supply0, demand, lower, low, high, idle, gain, loss0):
        """Correct wrong-direction cooling, not merely a small comfort miss."""
        cooling = demand < -0.04
        wrong = cooling & (supply0[0] >= high) & (loss0[1] > 0.15)
        if not np.any(wrong):
            return None
        best, best_key = None, None
        for setpoint in (285.0, *self.SAT_CHOICES, 295.0):
            supply = np.minimum(setpoint, mixed)
            s = supply[1]
            if np.any(supply[-1] >= high[wrong] - 0.5):
                continue
            heat = np.maximum(demand, 0.0) / np.maximum(1.0, self.DISCHARGE - low)
            cool = np.maximum(-demand, 0.0) / np.maximum(0.5, high - s)
            flow = np.minimum(1.60, np.maximum(heat, cool) / self.AIR)
            peak = max(1.0, float(flow.max()))
            damper = np.maximum(0.10, flow / peak)
            air = self.AIR * peak * damper
            heat_request = np.clip(lower - air * (s - low), 0.0, air * (self.DISCHARGE - s))
            valve = np.minimum(1.0, heat_request / (self.WATER * (350.0 - s)))
            _, loss, reheat, intercept = self.predicted(supply, air, valve, idle, gain, low, high)
            if np.any(loss > loss0 + 0.02) or np.any(loss[:, wrong] > loss0[:, wrong] - 0.10):
                continue
            # Priority: protect the previously heated cooling zones. Rank
            # similar feasible actions by estimated mechanical work/reheat.
            key = (round(float(loss[:, wrong].max()), 2),
                   float(air.sum() * ((mixed[1] - s) / 3.5 + 0.5 * peak**2) + reheat[1].sum()))
            if best_key is None or key < best_key:
                best = (setpoint, peak, damper, air, intercept[1], valve)
                best_key = key
        return best
