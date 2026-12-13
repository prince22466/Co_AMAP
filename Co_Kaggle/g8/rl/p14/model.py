"""Comfort-first pilot: coast thermally without reducing outdoor air."""
import numpy as np
from ..p10.model import PredictiveActor, ZoneResponse


class HorizonActor(PredictiveActor):
    """Cooling-only gate; run V40 on unknown signals or mixed loads."""

    def __init__(self, parent, *, horizon=12):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive number of steps")
        self.horizon = horizon
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.eligible = False
        self.coast = self.trim = 0

    def initial_gain(self, baseline, zones):
        start = 0
        for unit in baseline.ahus:
            end = start + len(unit["zones"])
            self.slices[id(unit)] = slice(start, end)
            start = end
        return super().initial_gain(baseline, zones)

    def targets(self, baseline, now, soon, people):
        bands = super().targets(baseline, now, soon, people)
        self.eligible = now and people > 0 and self.day_steps > 12
        return bands

    @staticmethod
    def advance(current, idle, gain, air, intercept):
        temp = (idle + gain * intercept) / (1.0 + gain * air)
        return temp, idle + ZoneResponse.MEMORY * (temp - current)

    def simulate(self, unit, outside, current, idle, gain, low, high, air0, recirc0,
                 setpoint, continuous, discrete, target_low, target_high):
        # The return-air offset is an uncertainty test, not a sensor reading.
        energy = []
        for offset in (-0.4, 0.4):
            x, free = current, idle
            chiller = fan = 0.0  # costs in kW-steps; fan uses a positive fixed-efficiency proxy
            for i in range(self.horizon):
                if i == 0:
                    air, recirc, sat = air0, recirc0, setpoint
                    pressure = float(continuous[unit["pressure"]])
                else:
                    lower, upper = (target_low - free) / gain, (target_high - free) / gain
                    demand = np.clip(np.zeros_like(free), lower, upper)
                    if np.max(np.abs(demand)) < 0.06:
                        air, recirc, sat, pressure = np.zeros_like(air0), 0.0, 305.0, -1.0
                    else:
                        # Re-plan V40 recovery on the simulated state, without
                        # changing live action arrays or the response estimator.
                        scratch_c, scratch_d = continuous.copy(), discrete.copy()
                        air, _, valves = super().dispatch(unit, outside, x, demand, lower, target_low,
                                                           target_high, scratch_c, scratch_d)
                        if np.any(valves > 1e-8):
                            return None
                        recirc = 0.5 * (1.0 + float(scratch_c[unit["recirc"]]))
                        sat = 295.0 + 10.0 * float(scratch_c[unit["supply"]])
                        pressure = float(scratch_c[unit["pressure"]])
                mixed = outside + recirc * (float(x.mean()) + offset - outside)
                supply = min(mixed, sat)
                x, free = self.advance(x, free, gain, air, air * supply)
                if (np.any(x < low) or np.any(x > high) or not np.isfinite(x).all()):
                    return None
                chiller += float(air.sum()) * max(0.0, mixed - supply) / 3.5
                fan += float(air.sum()) * max(0.0, pressure + 1.0) * (2.0 - recirc)
            if np.any(free < low) or np.any(free > high):
                return None
            energy.append((chiller, fan, np.maximum(x, free)))
        return energy

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air, intercept, valve = super().dispatch(unit, outside, current, demand, lower, low,
                                                 high, continuous, discrete)
        sl = self.slices.get(id(unit))
        if (not self.eligible or sl is None or demand.min() >= -0.06
                or np.any(valve > 1e-8) or np.any(demand > 0)
                or np.max(np.abs(self.response.last_delta[sl])) > 0.16):
            return air, intercept, valve
        gain = self.response.gain[sl]
        idle = low - gain * lower
        real_low, real_high = self.baseline.comfort
        # Treat every zone on the AHU as occupied. Preserve the running fan,
        # outdoor-air fraction, pressure and damper commands on the live step.
        lo = np.full_like(current, real_low + 0.12)
        hi = np.full_like(current, real_high - 0.12)
        if np.any(current < lo) or np.any(current > hi):
            return air, intercept, valve
        recirc = (1.0 + float(continuous[unit["recirc"]])) / 2.0
        sat = 295.0 + 10.0 * float(continuous[unit["supply"]])
        base = self.simulate(unit, outside, current, idle, gain, lo, hi, air, recirc, sat,
                             continuous, discrete, low, high)
        if base is None:
            return air, intercept, valve
        winner, best = None, 0.02
        mixed = outside + recirc * (float(current.mean()) - outside)
        for candidate in (min(305.0, sat + 1.0), min(305.0, sat + 3.0), 305.0):
            if min(mixed, candidate) <= min(mixed, sat) + 1e-6:
                continue
            trial = self.simulate(unit, outside, current, idle, gain, lo, hi, air, recirc,
                                  candidate, continuous, discrete, low, high)
            if trial is None:
                continue
            if any(fan > old_fan + 1e-9 for (_, fan, _), (_, old_fan, _) in zip(trial, base)):
                continue
            # Reserve enough modeled cooling to pay for any warmer terminal state.
            saving = min(old_c - c - np.sum(np.maximum(0.0, end - old_end) / gain) / 3.5
                         for (c, _, end), (old_c, _, old_end) in zip(trial, base))
            if saving > best:
                winner, best = candidate, saving
        if winner is None:
            return air, intercept, valve
        continuous[unit["supply"]] = (winner - 295.0) / 10.0
        if winner >= mixed + 0.4 * recirc:
            self.coast += 1
        else:
            self.trim += 1
        return air, air * min(mixed, winner), valve
