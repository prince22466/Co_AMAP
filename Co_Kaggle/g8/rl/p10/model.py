"""Learn zone responses from delayed measurements and dispatch physical loads."""

import math

import numpy as np


class ZoneResponse:
    """One bounded online estimate of K/kW per zone.

    The simulator samples the zone sensor *before* applying the step's heat.
    At decision t, the measurement reflects command t-2. Keep the two most
    recent commands as (intercept, conductance) pairs, so their net thermal
    power in kW can be evaluated at the actual end temperature.
    """

    MEMORY = 0.53

    def __init__(self, temperature, gain):
        self.gain = gain
        self.last = temperature
        zero = np.zeros_like(temperature)
        self.last_delta = self.last_power = zero
        self.observed = self.pending = (zero, zero)

    def predict(self, temperature):
        # Difference consecutive steps to remove slowly changing wall loads.
        # dT[t] ~ memory * dT[t-1] + gain * (power[t] - power[t-1]).
        intercept, conductance = self.observed
        power = intercept - conductance * temperature
        change = power - self.last_power
        delta = temperature - self.last
        response = delta - self.MEMORY * self.last_delta

        self.innovation = response / self.gain - change
        self.stable = (np.abs(change) < 0.06) & (np.abs(delta) < 0.15)

        # Small changes give unreliable gain estimates, particularly around
        # arrivals and changes in the building's scheduled internal gains.
        sample = np.divide(response, change, out=self.gain.copy(), where=np.abs(change) > 0.05)
        weight = 0.6 * np.minimum(1.0, (change / 1.1) ** 2)
        self.gain += weight * (np.clip(sample, 0.07, 1.3) - self.gain)

        # Solve the implicit air exchange balance for the pending command.
        intercept, conductance = self.pending
        trend = self.MEMORY * delta + self.gain * (intercept - conductance * temperature - power)
        current = temperature + trend / (1.0 + self.gain * conductance)
        pending_power = intercept - conductance * current
        idle = current + self.MEMORY * (current - temperature) - self.gain * pending_power
        self.last, self.last_delta, self.last_power = temperature, delta, power
        self.observed = self.pending
        return current, idle


class Departures:
    """Infer a vacancy only after two locally detected and counted departures.

    In the shipped occupancy model two people are assigned to each room.
    When one leaves, the sensible heat gain drops by about 0.07 kW. The
    aggregate count sees this a step before the delayed thermal measurement.
    Wait one more sample to check the local change against both neighbours.
    """

    def __init__(self, size):
        self.counts = np.zeros(size, dtype=int)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable):
        if not math.isfinite(people) or not 0 <= people <= 2 * len(self.counts):
            self.__init__(len(self.counts))
            return self.counts == 2
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            possible = self.stable & (error < 0.024) & (self.counts < 2)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, self.people - people))
        self.people = people
        self.drops = self.drops[1], drop
        return self.counts == 2


class PredictiveActor:
    """Use only the episode metadata, current observation and past commands."""

    # kW/K at full damper and 200 Pa, and full valve and 20 bar, respectively.
    AIR = 1.2 * 1.006 * 2.0 * math.sqrt(200.0 / 2000.0)
    WATER = 1000.0 * 4.18 * 0.108 * math.sqrt(20.0) / 3600.0
    DISCHARGE = 308.15

    def __init__(self, parent):
        self.parent = parent
        self.reset()

    def reset(self):
        self.baseline = None
        self.response = None
        self.pre_steps = self.day_steps = 0
        self.arrived = False
        self.departures = None

    @staticmethod
    def initial_gain(baseline, zones):
        """Use gateway zone areas as a prior when each VAV serves one room."""
        fallback = np.full(len(zones), 0.39)
        grid = getattr(baseline, "building_meta_data", {}).get("zone_map")
        if grid is None or np.ndim(grid) != 2 or not np.size(grid):
            return fallback
        import cv2

        count, _, stats, _ = cv2.connectedComponentsWithStats(
            (np.asarray(grid) == 0).astype(np.uint8), connectivity=4
        )
        if count != len(zones) + 1:
            return fallback
        # Resolve by sensor ID even if the AHU assignments are out of order.
        rooms = {baseline.fields.get(f"VAV_{i}_zone_air_temperature_sensor"): i
                 for i in range(1, count)}
        indices = [rooms.get(z["temperature"]) for z in zones]
        if None in indices or len(set(indices)) != len(zones):
            return fallback
        area = stats[indices, cv2.CC_STAT_AREA] * 0.20 ** 2
        return np.clip(46.0 / (area + 8.0), 0.12, 1.3)

    def targets(self, baseline, now, soon, people):
        low, high = baseline.comfort
        self.day_steps = self.day_steps + 1 if now else 0
        self.pre_steps = self.pre_steps + 1 if soon and not now else 0
        self.arrived = now and (self.arrived or people > 0)
        # An office may stay empty on a scheduled workday. Keep the morning
        # window open for late arrivals. Missing counts cannot suppress service.
        empty = people == 0 and ((self.day_steps > 6 and not self.arrived)
                                 or self.day_steps > 84)
        if now and self.day_steps >= 84:
            if self.departures is None:
                self.departures = Departures(len(self.response.gain))
            vacant = self.departures.update(people, self.response.innovation, self.response.stable)
        else:
            self.departures = None
            vacant = np.zeros_like(self.response.gain, dtype=bool)
        if (now and not empty) or self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2)
            return np.where(vacant, low - 4.0, low + margin), np.where(vacant, high + 4.0, high - margin)
        return np.full_like(vacant, low - 18.0, dtype=float), np.full_like(vacant, high + 20.0, dtype=float)

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline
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

        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = ZoneResponse(temperature, self.initial_gain(baseline, zones))
        current, idle = self.response.predict(temperature)
        low, high = self.targets(baseline, readings[0] >= 0.5, readings[1] >= 0.5, readings[2])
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
            if np.max(np.abs(demand[group])) < 0.06:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit, outside, current[group], demand[group], lower[group], low[group], high[group],
                continuous, discrete,
            )

        # Keep the tank ready in heating weather. A cold start takes several
        # steps. Keep the pump off until at least one valve requests water.
        peak = valves.max()
        if peak > 0 or min(outdoor) < 293.0 or temperature.min() < baseline.comfort[0]:
            continuous[baseline.water_supply] = 1.0
        if peak > 0:
            # Water flow is proportional to valve opening times sqrt(pressure).
            # Scale the shared pump once, preserving each coil's requested flow.
            scale = max(0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = 2.0 * scale ** 2 - 1.0
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = 2.0 * opening - 1.0
        self.response.pending = (intercept, air)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        """Turn signed kW requests into shared fan pressure and local air/water flows."""
        returning = current.mean()
        recirc, setpoint = 0.70, 305.0
        if demand.min() < -0.04 and demand.max() < 0.15:
            setpoint = 285.0
            if outside < returning - 1.0:
                recirc = np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70)
        supply = min(setpoint, recirc * returning + (1.0 - recirc) * outside)

        heating = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
        cooling = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(current, high) - supply)
        flow = np.minimum(1.60, np.maximum(heating, cooling) / self.AIR)
        peak = max(1.0, flow.max())
        # The running fan enforces a 10% damper minimum even in satisfied rooms.
        damper = np.maximum(0.10, flow / peak)
        air = self.AIR * peak * damper
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        capacity = self.WATER * (350.0 - supply)
        valve = np.minimum(1.0, reheat / capacity)

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = 0.2 * peak ** 2 - 1.0
        continuous[unit["supply"]] = (setpoint - 295.0) / 10.0
        continuous[unit["recirc"]] = 2.0 * recirc - 1.0
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = 2.0 * opening - 1.0
        return air, air * supply + valve * capacity, valve
