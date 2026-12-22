"""Weekday late-arrival/holiday ambiguity on the actual V68 controller entry point."""
import unittest
from unittest.mock import patch

import numpy as np

from Co_Kaggle.g8.rl.v67_candidates.export import load_controller
from Co_Kaggle.g8.submissions.test_v67_weekend import observation, policy


class HolidayRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controller = load_controller(68)["TransferPolicy"]

    def candidate(self):
        return self.controller(policy(67).baseline.building_meta_data, None)

    def late_history(self, p, temp=293):
        p.get_action(observation(0, 12, temp, True, True, 60))
        for tick in range(18):
            p.get_action(observation(1, 6 + tick / 12, temp, True, True, 0))
        p.get_action(observation(1, 7.5, temp, True, True, 1))

    def test_no_late_arrival_evidence_preserves_v67_on_a_hidden_holiday(self):
        old, p = policy(67), self.candidate()
        for candidate in (old, p):
            # Known capacity, but no complete observation of a late first arrival.
            candidate.get_action(observation(0, 12, 293, True, True, 60))
        for tick in range(24):
            obs = observation(2, 6 + tick / 12, 293, True, True, 0)
            orig, new = old.get_action(obs), p.get_action(obs)
            for key in orig:
                np.testing.assert_array_equal(orig[key], new[key])
            self.assertEqual(p.actor.holiday_mode, old.actor.holiday_mode)
            self.assertEqual(p.actor.holiday_probability, old.actor.holiday_probability)
        self.assertTrue(p.actor.holiday_mode)
        self.assertEqual(p.actor.latest_first_arrival, 0)

    def test_equal_empty_prefix_then_delayed_arrival_or_hidden_holiday(self):
        late, holiday, v67 = self.candidate(), self.candidate(), policy(67)
        for p in (late, holiday, v67):
            self.late_history(p)
        for tick in range(20):  # identical Tuesday inputs through 07:35
            obs = observation(2, 6 + tick / 12, 293, True, True, 0)
            a, b = late.get_action(obs), holiday.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            v67.get_action(obs)
            if tick == 5:  # V67 already classifies the empty 06:25 as a holiday
                self.assertTrue(v67.actor.holiday_mode)
                self.assertLess(late.actor.holiday_probability, .5)
            self.assertFalse(late.actor.holiday_mode)

        # The older generic V67 standby expires after 90 minutes; the new
        # guarded interval keeps the same bounded band instead of deep setback.
        self.assertTrue(late.actor.hold_arrival_standby)
        targets = late.actor.targets
        bands = []

        def capture(*args):
            band = targets(*args)
            bands.append(band)
            return band

        with patch.object(late.actor, "targets", side_effect=capture):
            late.get_action(observation(2, 6 + 20 / 12, 293, True, True, 0))
        self.assertGreaterEqual(bands[-1][0][0], 294 - late.actor.empty_day_widen_k)
        self.assertLessEqual(bands[-1][1][0], 297 + late.actor.empty_day_widen_k)

        late.get_action(observation(2, 6 + 21 / 12, 293, True, True, 1))
        self.assertTrue(late.actor.ctx_now and not late.actor.ctx_empty)
        self.assertFalse(late.actor.holiday_mode or late.actor.hold_arrival_standby)
        self.assertEqual(late.actor.latest_first_arrival, 21)

        # Actually empty, including all intervening ticks: threshold eventually
        # becomes reachable (23 = 18 ticks of shared delay + 5 evidence ticks).
        for tick in range(20, 24):
            holiday.get_action(observation(2, 6 + tick / 12, 293, True, True, 0))
        self.assertTrue(holiday.actor.holiday_mode)
        self.assertAlmostEqual(holiday.actor.hours_until_next_occupancy, 24 - 23 / 12)
        holiday.get_action(observation(2, 8, 293, True, True, 1))
        self.assertFalse(holiday.actor.holiday_mode)
        self.assertTrue(holiday.actor.ctx_now)

    def test_delayed_start_changes_actual_gateway_commands_on_a_cold_morning(self):
        old, p = policy(67), self.candidate()
        for candidate in (old, p):
            self.late_history(candidate, 288)
        for tick in range(6):
            obs = observation(2, 6 + tick / 12, 288, True, True, 0)
            baseline, guarded = old.get_action(obs), p.get_action(obs)
        np.testing.assert_array_equal(baseline["discrete_action"], [0, 0])
        np.testing.assert_array_equal(guarded["discrete_action"], [1, 1])

    def test_known_closed_weekday_and_weekend_without_hidden_date_oracle(self):
        p, old = self.candidate(), policy(67)
        # Observed schedule is off even at nominal weekday opening. We follow
        # the supplied schedule without inventing a holiday from the weekday.
        for obs in (observation(2, 6, 295), observation(5, 12, 295)):
            actual, baseline = p.get_action(obs), old.get_action(obs)
            for key in actual:
                np.testing.assert_array_equal(actual[key], baseline[key])
            self.assertFalse(p.actor.ctx_now)
        # One real attendee on a schedule-closed weekday vetoes suppression.
        p.get_action(observation(3, 10, 295, False, False, 1))
        self.assertTrue(p.actor.ctx_now and not p.actor.ctx_empty)
        self.assertFalse(p.actor.holiday_mode)
        # The physical schedule for thermal estimation is *not* fabricated.
        self.assertFalse(p.actor.prev_now)

    def test_missing_intervals_do_not_teach_a_late_first_arrival(self):
        p = self.candidate()
        p.get_action(observation(1, 6, 295, True, True, 0))
        p.get_action(observation(1, 8, 295, True, True, 1))  # gap
        self.assertEqual(p.actor.latest_first_arrival, 0)
        p.actor.latest_first_arrival = 30
        for tick in range(24):
            p.actor._closure_hours(p.baseline, 2, 6 + tick / 12, True, True, 0, 60)
        self.assertFalse(p.actor.holiday_mode)  # previous late opening delays the latch
        p.actor.reset()
        self.assertEqual(p.actor.latest_first_arrival, 0)
        self.assertFalse(p.actor.hold_arrival_standby)


if __name__ == "__main__":
    unittest.main()
