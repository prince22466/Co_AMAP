"""Research contract checks, independent of the simulator/Data."""
from collections import Counter
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .selective_policy import SelectiveRecoveryActor, select_late_rooms, additional_reheat


class SelectivePolicyTest(unittest.TestCase):
    def test_select_forecast_lateness_stable_and_capped(self):
        current = np.array([277., 280., 279., 279., 291., 273.])
        finish = np.array([294., 291., 288., 288., 290., np.nan])
        self.assertEqual(select_late_rooms(current, finish, 294, 2).tolist(), [2, 3])

    def test_heat_pulse_can_only_add_local_room_heat_to_available_capacity(self):
        valve = np.array([.5, 0.1, 0.9, .8])
        new, added = additional_reheat(
            np.array([1., 1., 1., 0.]), 288., valve, 0.4, 338., 308., 18.,
            np.array([True, False, True, True]),
        )
        np.testing.assert_allclose(new, [1., .1, 1., .8])
        np.testing.assert_allclose(added, [10., 0., 2., 0.])
        new, added = additional_reheat(
            np.ones(4), 340., valve, 0.4, 338., 308., 18., np.ones(4, dtype=bool),
        )
        np.testing.assert_array_equal(new, valve)
        np.testing.assert_array_equal(added, np.zeros(4))

    def test_area_mode_causal_cohort_and_bounded_first_morning(self):
        actor = SelectiveRecoveryActor(None, mode="lead", forecast_kind="area")
        actor.ctx_weekday, actor.ctx_hod, actor.ctx_tank = True, 4 + 40/60, 350.
        actor.ctx_outdoor = [251.]
        actor.hvac_id = SimpleNamespace(is_ashp=False)
        actor._known_areas = np.array([2000., 8000., 2000., 2000., 2000.])
        actor.response = SimpleNamespace(
            prev_current=np.array([274., 277., 281., 282., 283.]),
            recovery_idle=np.array([274., 277., 281., 282., 283.]),
        )
        baseline = SimpleNamespace(
            comfort=(294., 297.), building_meta_data={"morning_start_hour": 6.},
            ahus=[{"zones": [{"temperature": i} for i in range(5)]}],
            fields={f"VAV_{i}_zone_air_temperature_sensor": i for i in range(5)},
        )
        low, high = np.full(5, 276.), np.full(5, 310.)
        with patch("Co_Kaggle.g8.rl.p23.model.AdaptiveBuildingActor.targets",
                   return_value=(low, high)):
            proposed, unchanged = actor.targets(baseline, False, False, 0.)
            self.assertListEqual(actor._chosen.tolist(), [1, 0, 2, 3])
            self.assertIs(unchanged, high)
            np.testing.assert_allclose(proposed, [276.,278.5,282.5,283.5,276.])
            self.assertEqual(actor.recovery_counts["target_change_steps"], 1)
            actor.targets(baseline, False, True, 0.)
            self.assertIs(actor.targets(baseline, False, False, 0.)[0], low)
            self.assertEqual(actor.recovery_counts["screened_steps"], 1)
        self.assertIsInstance(actor.recovery_counts, Counter)


    def test_piggyback_cannot_start_a_stock_idle_ahu(self):
        actor = SelectiveRecoveryActor(None, mode="piggyback")
        actor._base_lower = np.array([277., 280.])
        actor.response = SimpleNamespace(gain=np.array([.4, .4]))
        unit = {"run": 0}
        actor.slices[id(unit)] = slice(0, 2)
        raw = np.array([278., 280.])
        continuous = np.zeros(2)
        discrete = np.zeros(1, dtype=int)
        with patch("Co_Kaggle.g8.rl.p23.model.AdaptiveBuildingActor.dispatch") as dispatch:
            zero = actor.dispatch(
                unit, 251., raw, np.array([2.5, 0.]), np.array([2.5, 0.]),
                np.array([279., 280.]), np.array([310., 310.]), continuous, discrete,
            )
        dispatch.assert_not_called()
        self.assertEqual(actor.recovery_counts["idle_ahu_vetoes"], 1)
        self.assertFalse(discrete.any())
        for arr in zero:
            np.testing.assert_array_equal(arr, [0., 0.])

    def test_piggyback_carryover_preserves_flush_and_stock_idle(self):
        actor = SelectiveRecoveryActor(None, mode="piggyback")
        actor._chosen = np.array([0])
        actor._regular_pulse = True
        actor.ctx_hod = 5.25
        low, high = np.array([293.9, 292.]), np.array([298., 298.])
        current = np.array([290., 290.])
        baseline = SimpleNamespace(comfort=(294., 298.))
        with patch("Co_Kaggle.g8.rl.p23.model.AdaptiveBuildingActor._pre_recovery_targets",
                   side_effect=[None, (low, high, True), (low, high, False)]):
            args = (245., current, current, slice(0, 2), baseline)
            self.assertIsNone(actor._pre_recovery_targets(*args))
            flushed = actor._pre_recovery_targets(*args)
            self.assertIs(flushed[0], low)
            new = actor._pre_recovery_targets(*args)
        np.testing.assert_allclose(new[0], [294., 292.])
        self.assertIs(new[1], high)
        self.assertEqual(actor.recovery_counts["regular_room_bias_steps"], 1)


if __name__ == "__main__":
    unittest.main()
