class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Treat delayed group arrival as an alternative to an empty weekday holiday."""

    def reset(self):
        super().reset()
        self.latest_first_arrival = 0
        self.hold_arrival_standby = False

    def _closure_hours(self, baseline, dow, hod, now, soon, people, rooms):
        previous_empty = self._last_empty
        was_latched = self._holiday_day == dow
        self.hold_arrival_standby = False
        hours = super()._closure_hours(baseline, dow, hod, now, soon, people, rooms)

        if (dow is None or dow >= 5 or not math.isfinite(hod)
                or not 0 <= baseline.morning < baseline.evening <= 24
                or not math.isfinite(people)):
            return hours
        clock = round(hod * 12) % 288
        elapsed = clock - round(baseline.morning * 12)
        if people > 0:
            # One person vetoes closure. Even a schedule-closed weekday may
            # have visitors during normal business hours. Avoid mistaking the
            # last occupied interval at normal evening closing for a new arrival.
            if not now and 0 <= elapsed and clock < round(baseline.evening * 12):
                self._unscheduled_arrival = True
            if now and 0 < elapsed <= 72 and previous_empty == (dow, elapsed - 1):
                # Learn only from a contiguous workday opening where original
                # V67 would *already* have classified closure before this person.
                # A normally timed arrival is not evidence for a shared delay.
                count = max(rooms, self.peak_people)
                if self._empty_weekday_score(elapsed - 1, count) >= self.HOLIDAY_THRESHOLD:
                    self.latest_first_arrival = max(self.latest_first_arrival, elapsed)
            return hours

        if (not self.latest_first_arrival or people != 0 or not now or was_latched
                or self._last_empty != (dow, elapsed)):
            return hours
        # A whole group can be late together. Only count independent arrival
        # opportunities AFTER that shared delay, not rooms x ticks from opening.
        elapsed_after_delay = max(0, elapsed - self.latest_first_arrival)
        old_score = self.holiday_probability
        self.holiday_probability = self._empty_weekday_score(
            elapsed_after_delay, max(rooms, self.peak_people)
        )
        if self.holiday_probability < self.HOLIDAY_THRESHOLD:
            self._holiday_day = None
            self.holiday_mode = False
            self.hold_arrival_standby = old_score >= self.HOLIDAY_THRESHOLD
            return None
        # The conservative score cannot exceed the original score, so V67 has
        # already latched the closure and computed its recovery deadline.
        return hours

    def _empty_weekday_score(self, intervals, count):
        prior = self.HOLIDAY_PRIOR
        no_arrivals = (1.0 - self.ARRIVAL_CHANCE) ** (intervals * count)
        return prior / (prior + (1.0 - prior) * no_arrivals)

    def targets(self, baseline, now, soon, people):
        low, high = super().targets(baseline, now, soon, people)
        if (self.hold_arrival_standby and now and people == 0
                and not self.arrived and not self.ctx_eod_off):
            # Suppressing the holiday latch alone is insufficient: generic V67
            # empty-day targets fall through to deep night setback after 90 min.
            lo, hi = baseline.comfort
            return (np.maximum(low, lo - self.empty_day_widen_k),
                    np.minimum(high, hi + self.empty_day_widen_k))
        return low, high
