"""Run from the repository root with python -m unittest Co_Kaggle.g8.submissions.test_v67_weekend."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from Co_Kaggle.g8.rl.common.simulator import load_controller


def policy(version):
    path = Path(__file__).with_name(f"submission-nb - Version {version}.ipynb")
    meta = dict(
        n_continuous_action=7, n_discrete_action=2,
        temp_indices=[0], pressure_indices=[1, 4], recirculation_indices=[2], water_indices=[3],
        comfort_temp_window=(294, 297), eco_temp_window=(289, 298),
        morning_start_hour=6, evening_start_hour=19,
        observation_field_names=[
            "hod_cos_000", "hod_sin_000", "dow_cos_000", "dow_sin_000",
            "ahs_ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "comfort_mode_now", "comfort_mode_soon",
            "num_occupants",
        ],
        ahu_zone_assignments={"ahu_1": ["room_1"]},
        zone_action_indices={"VAV_1": {
            "supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6,
        }},
    )
    return load_controller(version, path=path)(meta, None)


def observation(day, hour, temp=278, now=False, soon=False, people=0):
    h, d = 2 * np.pi * hour / 24, 2 * np.pi * day / 7
    return np.array([np.cos(h), np.sin(h), np.cos(d), np.sin(d),
                     270, 350, temp, now, soon, people], dtype=np.float32)


class WeekendTest(unittest.TestCase):
    def setUp(self):
        self.p = policy(67)
        self.actor = self.p.actor

    def test_weekend_boundaries(self):
        for day, hour, expected in [(4, 19, 59), (5, 6, 48), (6, 6, 24), (0, 0, 6),
                                    (0, 5, 1), (0, 5 + 55 / 60, 1 / 12)]:
            with self.subTest(day=day, hour=hour):
                self.p.get_action(observation(day, hour, soon=expected <= 1))
                self.assertAlmostEqual(self.actor.hours_until_next_occupancy, expected)
                self.assertEqual(self.actor.ctx_weekday, day < 5)

    def test_custom_opening(self):
        self.p.baseline.morning = 8
        self.p.get_action(observation(6, 23))
        self.assertEqual(self.actor.hours_until_next_occupancy, 9)

    def test_schedule_and_occupancy_override(self):
        for obs in [observation(4, 18), observation(5, 10, now=True),
                    observation(6, 10, people=1), observation(6, 10, soon=True),
                    observation(0, 5), observation(0, 6, now=True)]:
            self.p.get_action(obs)
            self.assertIsNone(self.actor.hours_until_next_occupancy)

    def test_missing_clock(self):
        for i in [0, 2]:
            obs = observation(6, 10)
            obs[i:i+2] = 0
            self.p.get_action(obs)
            self.assertIsNone(self.actor.hours_until_next_occupancy)

    def test_recovery_and_reset(self):
        for temp in (278, 313):
            self.p.get_action(observation(0, 4, temp))
            self.assertTrue(self.actor.deep_weekend_setback)
            self.p.get_action(observation(0, 5, 290, soon=True))
            self.assertTrue(self.actor.deep_weekend_setback)
            self.p.get_action(observation(0, 6, 294, now=True, soon=True, people=1))
            self.assertFalse(self.actor.deep_weekend_setback)

    def test_setback_tightens_towards_opening(self):
        self.p.get_action(observation(0, 3))
        self.actor.response.gain[:] = 1.0
        early = self.actor._night_setback_band(self.p.baseline, 294, 297)
        self.actor.hours_until_next_occupancy = 2
        late = self.actor._night_setback_band(self.p.baseline, 294, 297)
        self.assertGreater(late[0][0], early[0][0])
        self.assertLess(late[1][0], early[1][0])

    def test_weekday_actions_match_v53(self):
        old = policy(53)
        for obs in [observation(2, 22), observation(3, 4), observation(3, 5, soon=True),
                    observation(3, 6, 291, now=True, soon=True, people=1)]:
            reference, actual = old.get_action(obs), self.p.get_action(obs)
            for key in reference:
                np.testing.assert_array_equal(reference[key], actual[key])


class HolidayTest(unittest.TestCase):
    def setUp(self):
        self.p = policy(67)
        self.actor = self.p.actor

    def empty_morning(self, day, intervals=24):
        # Use the same one-room fixture with a previously observed building peak.
        self.p.get_action(observation((day - 1) % 7, 12, 295, True, True, 30))
        for step in range(intervals + 1):
            self.p.get_action(observation(day, 6 + step / 12, 295, now=True, soon=True))

    def test_posterior_uses_previous_peak_and_counts_completed_intervals(self):
        def probability(peak):
            self.actor.reset()
            self.actor.peak_people = peak
            for tick in range(6):
                self.actor._closure_hours(self.p.baseline, 2, 6 + tick / 12, True, True, 0, 30)
            return self.actor.holiday_probability

        self.assertAlmostEqual(probability(0), 1 / (1 + 24 * (35 / 36) ** 150))
        self.assertFalse(self.actor.holiday_mode)
        self.assertGreater(probability(60), 0.99)
        self.assertTrue(self.actor.holiday_mode)

    def test_progressive_standby(self):
        self.p.get_action(observation(1, 12, 295, True, True, 30))
        self.p.get_action(observation(2, 5, 295, soon=True))
        bands = []
        for tick in range(7):
            self.actor._closure_hours(self.p.baseline, 2, 6 + tick / 12, True, True, 0, 1)
            low, high = self.actor.targets(self.p.baseline, True, True, 0)
            if tick >= 4:
                bands.append((low[0], high[0]))
        self.assertTrue(all(b[0] < a[0] and b[1] > a[1] for a, b in zip(bands, bands[1:])))
        self.assertFalse(self.actor.holiday_mode)

    def test_next_opening_and_midnight(self):
        self.empty_morning(2)
        self.assertTrue(self.actor.holiday_mode)
        self.assertFalse(self.actor.ctx_now or self.actor.ctx_soon or self.actor.ctx_weekday)
        self.assertEqual(self.actor.hours_until_next_occupancy, 22)
        self.p.get_action(observation(2, 23))
        self.assertEqual(self.actor.hours_until_next_occupancy, 7)
        self.p.get_action(observation(3, 4))
        self.assertEqual(self.actor.hours_until_next_occupancy, 2)
        self.assertTrue(self.actor.deep_weekend_setback)
        self.p.get_action(observation(3, 5, soon=True))
        self.assertTrue(self.actor.ctx_soon)
        self.assertEqual(self.actor.hours_until_next_occupancy, 1)
        self.p.get_action(observation(3, 6, 295, now=True, soon=True))
        self.assertFalse(self.actor.holiday_mode)
        self.assertAlmostEqual(self.actor.holiday_probability, self.actor.HOLIDAY_PRIOR)

    def test_friday_holiday_carries_to_monday(self):
        self.empty_morning(4)
        self.assertEqual(self.actor.hours_until_next_occupancy, 70)
        self.p.get_action(observation(5, 0))
        self.assertEqual(self.actor.hours_until_next_occupancy, 54)

    def test_one_arrival_exits_immediately_and_prevents_reentry(self):
        self.empty_morning(1)
        self.assertTrue(self.actor.holiday_mode)
        action = self.p.get_action(observation(1, 8.5, 285, True, True, 1))
        self.assertTrue(action["discrete_action"].any())
        self.assertTrue(self.actor.ctx_now)
        self.assertFalse(self.actor.holiday_mode)
        self.assertIsNone(self.actor.hours_until_next_occupancy)
        self.p.get_action(observation(1, 9, 295, True, True))
        self.assertEqual(self.actor.holiday_probability, 0)

    def test_missing_observations_and_midday_start_are_not_evidence(self):
        self.p.get_action(observation(1, 12, 295, True, True, 60))
        for tick in (0, 1, 2, 4, 5, 6, 7, 8, 24, 60):
            self.p.get_action(observation(2, 6 + tick / 12, 295, True, True))
            self.assertFalse(self.actor.holiday_mode)
        self.empty_morning(3)
        self.p.get_action(observation(3, 8.5, 295, True, True, np.nan))
        self.assertFalse(self.actor.holiday_mode)

    def test_unscheduled_arrival_and_normal_closing(self):
        self.p.get_action(observation(5, 12, people=1))
        self.assertTrue(self.actor.ctx_now)
        self.p.get_action(observation(5, 13))
        self.assertFalse(self.actor.ctx_now)
        self.p.get_action(observation(1, 19, people=1))
        self.assertFalse(self.actor.ctx_now)


class FloorPlanTest(unittest.TestCase):
    def setUp(self):
        self.p = policy(67)
        self.actor = self.p.actor
        # Two equal rooms, one exterior face on the left. The right edge
        # has an opening in the floor plan, closed only in the zone map.
        grid = np.ones((5, 9), dtype=int)
        grid[2, [0, 8]] = 2
        grid[2, [2, 3, 5, 6]] = 0
        self.plan = grid.copy()
        self.plan[2, 7] = 0
        self.meta = {"zone_map": grid, "floor_plan": self.plan}
        self.base = SimpleNamespace(
            building_meta_data=self.meta,
            fields={f"VAV_{i}_zone_air_temperature_sensor": i for i in (1, 2)},
        )
        self.zones = [{"temperature": 2}, {"temperature": 1}]

    def test_exterior_faces_in_ahu_order(self):
        np.testing.assert_array_equal(self.actor._room_areas(self.base, self.zones), [2, 2])
        np.testing.assert_array_equal(self.actor.wall_exposure, [0, 0.5])
        self.plan[2, 7] = 1
        self.actor._room_areas(self.base, self.zones)
        np.testing.assert_array_equal(self.actor.wall_exposure, [0.5, 0.5])

    def test_missing_or_inconsistent_plan_preserves_areas(self):
        self.actor._room_areas(self.base, self.zones)
        for plan in [None, [[1], [1, 2]], self.plan.T, self.plan + 1, np.zeros_like(self.plan),
                     np.where(self.plan == 0, 1, self.plan)]:
            self.meta["floor_plan"] = plan
            np.testing.assert_array_equal(self.actor._room_areas(self.base, self.zones), [2, 2])
            self.assertIsNone(self.actor.wall_exposure)

    def test_ambiguous_vav_mapping_disables_geometry(self):
        self.assertIsNone(self.actor._room_areas(self.base, self.zones[:1] * 2))
        self.assertIsNone(self.actor.wall_exposure)

    def test_exposed_room_starts_earlier_with_same_bounds(self):
        self.p.get_action(observation(0, 3))
        self.actor.response.gain = np.ones(2)
        self.actor.wall_exposure = np.array([0., .05])

        def bands(hours):
            self.actor.hours_until_next_occupancy = hours
            return self.actor._night_setback_band(self.p.baseline, 294, 297)

        original = {h: bands(h) for h in (None, 5, 4, 3, 2, 1)}
        self.assertFalse(self.actor.floor_plan_recovery)
        self.actor.floor_plan_recovery = True
        for h, (cold, hot) in original.items():
            low, high = bands(h)
            np.testing.assert_array_equal(high, hot)
            self.assertEqual(low[0], cold[0])
            if h in (2, 3):
                self.assertAlmostEqual(low[1], 294 - 14 - 4 * (h - 1) / 3)
                self.assertGreater(low[1], cold[1])
            else:
                np.testing.assert_array_equal(low, cold)
        self.actor.wall_exposure = None
        np.testing.assert_array_equal(bands(3), original[3])

    def test_default_actions_with_and_without_a_plan(self):
        reference = policy(67)
        grid = np.ones((5, 5), dtype=np.int32)
        grid[1:4, 1:4] = 0
        for controller in (reference, self.p):
            controller.baseline.building_meta_data["zone_map"] = grid
        self.p.baseline.building_meta_data["floor_plan"] = grid.copy()
        for hour in (2, 3, 4, 5):
            obs = observation(0, hour, soon=hour == 5)
            expected, actual = reference.get_action(obs), self.p.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key])
        self.assertIsNone(reference.actor.wall_exposure)
        np.testing.assert_allclose(self.actor.wall_exposure, [12 / 9])
