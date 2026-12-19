"""Behavioral checks for the research-only staged recovery estimate."""
import unittest

import numpy as np

from .staged_forecast import PRIOR, forecast_finish, forecast_trajectory


class StagedForecastTest(unittest.TestCase):
    def test_big_rooms_and_cold_air_limit_first_hour_warming(self):
        actual = forecast_finish(
            [276.0] * 4, [258.0, 258.0, 272.0, 272.0],
            idle_steps=4, room_area_cells=[1200, 6500, 1200, 6500],
            idle_drift_k_per_step=[-.08] * 4, parameters=PRIOR,
        )
        self.assertLess(actual[1], actual[0])
        self.assertLess(actual[3], actual[2])
        self.assertLess(actual[1], actual[3])
        self.assertTrue(np.all(actual <= 294.11))

    def test_falling_discharge_headroom_and_area_are_not_fixed_rate(self):
        result = forecast_trajectory(
            [275.0, 277.0], 255.0, idle_steps=4, heat_steps=12,
            room_area_cells=[1800, 6000], idle_drift_k_per_step=0.0, parameters=PRIOR,
        )
        self.assertEqual(result.shape, (12, 2))
        steps = np.diff(np.vstack(([275.0, 277.0], result)), axis=0)
        self.assertGreater(float(np.ptp(steps, axis=0).min()), .10)
        self.assertLess(result[-1, 1], result[-1, 0])

    def test_drift_uses_prior_timesteps_and_does_not_mutate_input(self):
        raw = np.array([277.0])
        result = forecast_finish(
            raw, 255.0, idle_steps=4, room_area_cells=[6500],
            idle_drift_k_per_step=-0.1, parameters=PRIOR,
        )
        nodrift = forecast_finish(
            raw, 255.0, idle_steps=4, room_area_cells=[6500],
            idle_drift_k_per_step=0.0, parameters=PRIOR,
        )
        self.assertLess(result[0], nodrift[0])
        np.testing.assert_array_equal(raw, [277.0])

    def test_validation(self):
        for conditions in (
            dict(current_k=[]), dict(current_k=[float("nan")]),
            dict(outdoor_k=[float("inf")]), dict(room_area_cells=[0.0]),
            dict(idle_steps=-1), dict(heat_steps=0), dict(heat_steps=13),
            dict(idle_drift_k_per_step=float("nan")), dict(floor_k=float("inf")),
        ):
            default = dict(current_k=[280.0], outdoor_k=260.0, idle_steps=4)
            default.update(conditions)
            with self.subTest(**conditions), self.assertRaises(ValueError):
                forecast_finish(**default)


if __name__ == "__main__":
    unittest.main()
