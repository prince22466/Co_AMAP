"""Run from the repository root with python -m unittest Co_Kaggle.g8.submissions.test_v67_weekend."""

from pathlib import Path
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
