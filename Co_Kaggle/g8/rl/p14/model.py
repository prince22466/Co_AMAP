"""Comfort-first pilot: coast thermally without reducing outdoor air."""
import numpy as np
from ..p10.model import PredictiveActor, ZoneResponse


class HorizonActor(PredictiveActor):
    """Warm-weather cooling only. V40 owns all other modes and fallbacks."""

    def __init__(self, parent, *, horizon=12):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive number of steps")
        self.horizon = horizon
        self.decisions = {}
        self.coast = self.trim = 0
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.eligible = False
        self.forecast = None

    def initial_gain(self, baseline, zones):
        start = 0
        for unit in baseline.ahus:
            end = start + len(unit["zones"])
            self.slices[id(unit)] = slice(start, end)
            start = end
        return super().initial_gain(baseline, zones)

    def targets(self, baseline, now, soon, people):
        bands = super().targets(baseline, now, soon, people)
        self.eligible = (now and soon and np.isfinite(people) and people > 0
                         and self.day_steps > 12)
        return bands

    @staticmethod
    def advance(current, idle, gain, air, intercept):
        temp = (idle + gain * intercept) / (1.0 + gain * air)
        return temp, idle + ZoneResponse.MEMORY * (temp - current)

    @staticmethod
    def kw(air, peak, lift):
        # kW/K -> m³/s. Fan includes intake and the 30% exhaust stream.
        total = air.sum(axis=1)
        fan = total / (1.2 * 1.006) * (200 * peak**2) * 1.30 / 900.
        return fan + total * lift / 3.5

    # All shipped scenario handlers specify 20 m³/s, the class default is
    # 8.67. Reject near that lower cap: actual flow is prorated on overload.
    MAX_FLOW_M3_S = 8.5

    def simulate(self, outside, current, idle, gain, low, high, air0, peak0):
        """One first action, then the same V40 recovery law on each trajectory.

        Vectorize over V40, a ventilation-only command and conditioned actions,
        each at two return-air offsets. Hold weather and internal loads fixed.
        Only the cooling-only V40 branch is modelled: never silently ignore a
        transition to mixed load, reheat, or a saturated cooling command.
        """
        sat = np.array([285., 305., 285.5, 286., 287., 289., 291., 293.])
        # Solve (idle + g*a*SAT)/(1+g*a) <= target. Keep each damper
        # at least as open as V40 and use the same pressure and outdoor share.
        target = high - 0.02
        first = np.tile(air0, (len(sat), 1))
        required = (idle - target) / (gain * (target - sat[2:, None]))
        first[2:] = np.maximum(air0, required)
        feasible = np.all(first <= self.AIR * peak0 + 1e-10, axis=1)
        air = np.repeat(first, 2, axis=0)
        offsets = np.tile([-.4, .4], len(sat))
        setpoint = np.repeat(sat, 2)
        peak = np.full(len(offsets), peak0)
        valid = np.repeat(feasible, 2)
        x = np.broadcast_to(current, air.shape)
        free = np.broadcast_to(idle, air.shape)
        energy = np.zeros(len(offsets))
        for step in range(self.horizon):
            if step:
                request = (free - high) / gain
                on = request.max(axis=1) >= .06
                valid &= np.all(free >= low, axis=1)
                required = np.maximum(0., request) / np.maximum(1., np.minimum(x, high) - 285.)
                peak = np.clip(required.max(axis=1) / self.AIR, 1., 1.60)
                air = np.clip(required, .1 * self.AIR * peak[:, None], self.AIR * peak[:, None])
                air[~on] = 0.
                setpoint = 285.
            valid &= air.sum(axis=1) <= self.MAX_FLOW_M3_S * 1.2 * 1.006
            if not valid[:2].all() or not valid[2:].any():
                return "flow_or_load", None
            mixed = .7 * (x.mean(axis=1) + offsets) + .3 * outside
            supply = np.minimum(setpoint, mixed)
            if step == 0:
                valid[2:4] &= mixed[2:4] <= 305.  # coast means no chiller
            x, free = self.advance(x, free, gain, air, air * supply[:, None])
            energy += self.kw(air, peak, mixed - supply)
            # V40 aims 0.10 K inside the true band. Apply the tighter
            # 0.12 K reserve only to a replacement, not to the past or V40.
            valid &= np.all((x >= low - 1e-8) & (x <= high + 1e-8), axis=1)
            if not step:
                valid[2:] &= np.all((x[2:] >= low + .02 - 1e-8) & (x[2:] <= target + 1e-8), axis=1)
                if not valid[2:].any():
                    return "first_reserve", None
            if not valid[:2].all():
                return "reference_recovery", None
            if not valid[2:].any():
                return "trial_recovery", None

        # A warm no-air estimate is not a comfort violation under active
        # cooling. Instead debit any residual temperature above the reference.
        x = x.reshape(len(sat), 2, -1)
        cost = energy.reshape(len(sat), 2)
        debt = np.sum(np.maximum(0., x - x[0]) / gain, axis=2) / 3.5
        saving = np.min(cost[0] - cost - debt, axis=1)
        saving[~valid.reshape(-1, 2).all(axis=1)] = -np.inf
        index = int(np.argmax(saving))
        if not np.isfinite(saving[index]) or saving[index] <= .02:
            return "net_cost", None
        return ("coast" if index == 1 else "trim"), (sat[index], first[index], float(saving[index]))

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        original = super().dispatch(unit, outside, current, demand, lower, low,
                                    high, continuous, discrete)
        air, _, valve = original
        sl = self.slices.get(id(unit))
        real_low, real_high = self.baseline.comfort
        choice = None
        if not self.eligible or sl is None:
            reason = "schedule"
        elif demand.min() >= -.06 or np.any(demand > 0) or np.any(valve > 0):
            reason = "load"
        elif (outside < real_high or np.any(low < real_low) or np.any(high > real_high)
              or real_low <= 286 or real_high - .12 <= 293 or real_high - real_low <= .24):
            reason = "regime"
        elif np.max(np.abs(self.response.last_delta[sl])) > .16:
            reason = "motion"
        elif np.any(current < real_low) or np.any(current > real_high):
            reason = "current"
        else:
            gain = self.response.gain[sl]
            idle = low - gain * lower
            peak = max(1., np.sqrt((1. + float(continuous[unit["pressure"]])) / .2))
            reason, choice = self.simulate(outside, current, idle, gain, low, high, air, peak)
        self.decisions[reason] = self.decisions.get(reason, 0) + 1
        if choice is None:
            return original
        sat, selected, saving = choice
        self.forecast = saving
        continuous[unit["supply"]] = (sat - 295.) / 10.
        for zone, opening in zip(unit["zones"], selected / (self.AIR * peak)):
            idx = zone["damper"]
            continuous[idx] = max(continuous[idx], 2. * min(1., opening) - 1.)
        if reason == "coast":
            self.coast += 1
        else:
            self.trim += 1
        mixed = .7 * float(current.mean()) + .3 * outside
        return selected, selected * min(mixed, sat), valve
