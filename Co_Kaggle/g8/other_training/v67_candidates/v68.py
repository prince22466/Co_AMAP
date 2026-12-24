# V68: recovery lead for cold rooms with observed evidence of slow warm-up.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Keep normal recovery; optionally bring *one* weak room per AHU forward.

    The fastest recent observed warming under substantial repeated heating is
    an empirical reference, NOT a thermodynamic limit or an arrival guarantee.
    We intentionally abstain in new buildings until comparable evidence exists.
    """
    def reset(self):
        super().reset()
        self._v68_samples = []
        self._v68_previous_strong = None
        self._v68_command_fifo = [None, None]
        self._v68_last_tick = None
        self.v68_target_raises = 0

    def apply(self, baseline, obs, nominal):
        hod, dow = self._decode_time(baseline, obs)
        tick = (288 * dow + round(12 * hod) % 288
                if dow is not None and math.isfinite(hod) else None)
        if (tick is None or self._v68_last_tick is None
                or (tick - self._v68_last_tick) % (7 * 288) != 1):
            # A gap invalidates call-indexed command alignment and sample age.
            self._v68_samples.clear()
            self._v68_previous_strong = None
            self._v68_command_fifo = [None, None]
        result = super().apply(baseline, obs, nominal)
        r = self.response
        if r is None or self.baseline is not baseline:
            return result

        self._v68_last_tick = tick
        # The temperature difference observed at t reflects command t-2.
        # A warming sample needs consecutive strong net-valve commands and a
        # measured response. Nominal valve power alone is NOT delivered heat.
        supported = (tick is not None and not self.prev_now and self.ctx_people == 0
                     and self.ctx_outdoor is not None and 310 <= self.ctx_tank <= 350)
        lagged = self._v68_command_fifo.pop(0)
        if supported and lagged is not None:
            strong, weather, tank, temperature = lagged
            stable_weather = np.zeros_like(strong)
            for i, unit in enumerate(baseline.ahus):
                stable_weather[self.slices[id(unit)]] = abs(self.ctx_outdoor[i] - weather[i]) <= 4.
            mask = (strong & stable_weather & (abs(self.ctx_tank - tank) <= 6.)
                    & np.isfinite(r.last_delta) & (np.abs(r.last_delta) <= 1.5))
            if np.any(mask):
                self._v68_samples.append((
                    r.steps, weather, tank, temperature, np.where(mask, r.last_delta, np.nan),
                ))
                # At most 96 qualifying transitions, additionally age-limited in use.
                if len(self._v68_samples) > 96:
                    del self._v68_samples[0]
        valves = self.previous_valves if supported else None
        strong = None if valves is None else np.asarray(valves) >= 0.6
        previous = self._v68_previous_strong
        if strong is not None and previous is not None:
            self._v68_command_fifo.append((
                strong & previous, np.asarray(self.ctx_outdoor, dtype=float).copy(),
                float(self.ctx_tank), r.last.copy(),
            ))
        else:
            self._v68_command_fifo.append(None)
        self._v68_previous_strong = strong
        return result

    def _night_setback_band(self, baseline, low, high):
        original_low, original_high = super()._night_setback_band(baseline, low, high)
        hours = self.hours_until_next_occupancy
        if hours is None:
            hours = self.weekday_recovery_hours
        if (not self.dynamic_setback or self.ctx_now or self.ctx_soon or self.ctx_people != 0
                or hours is None or not 3.0 < hours <= 4.0 or len(self._v68_samples) < 3
                or self.ctx_outdoor is None or not 310 <= self.ctx_tank <= 350):
            return original_low, original_high
        r = self.response
        forecast = r.wall_forecast if r.wall_forecast is not None else r.material_forecast
        if forecast is None:
            return original_low, original_high
        current = forecast[0]
        steps = max(1, round(12 * hours) - 1)
        revised = original_low.copy()
        for idx, unit in enumerate(baseline.ahus):
            sl = self.slices[id(unit)]
            temp = current[sl]
            # Require similar outdoor, tank, and room temperatures. Use the
            # best observed five-minute gain to avoid extrapolating one sluggish tick.
            count = np.zeros(len(temp), dtype=int)
            best = np.full(len(temp), -np.inf)
            for tick, weather, tank, measured, delta in self._v68_samples:
                if (r.steps - tick > 7 * 288 or abs(self.ctx_tank - tank) > 6.
                        or not abs(self.ctx_outdoor[idx] - weather[idx]) <= 4.):
                    continue
                match = np.isfinite(delta[sl]) & (np.abs(measured[sl] - temp) <= 4.)
                count += match
                best = np.where(match, np.maximum(best, delta[sl]), best)
            gap = low - temp - steps * best
            eligible = ((count >= 3) & (best > 0.02) & (gap > 2.0)
                        & (r.last[sl] < low - 2.) & (np.abs(r.last[sl] - temp) <= 1.))
            # The proposed rise is capped by demonstrated warming and by
            # 0.25 K/step. Never loosen V67's band or change cooling.
            increment = np.minimum(np.minimum(best, 0.25), gap / steps)
            proposal = np.minimum(low, temp + increment)
            eligible &= proposal > original_low[sl]
            if np.any(eligible):
                j = int(np.argmax(np.where(eligible, gap, -np.inf)))
                revised[sl.start + j] = proposal[j]
                self.v68_target_raises += 1
        return revised, original_high
