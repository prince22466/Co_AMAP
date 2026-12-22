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

    def test_weekday_actions_match_v53_without_prevention_or_dynamic_setback(self):
        self.actor.dynamic_setback = False
        self.actor.prevent_emergencies = False
        old = policy(53)
        for obs in [observation(2, 22), observation(3, 4), observation(3, 5, soon=True),
                    observation(3, 6, 291, now=True, soon=True, people=1)]:
            reference, actual = old.get_action(obs), self.p.get_action(obs)
            for key in reference:
                np.testing.assert_array_equal(reference[key], actual[key])


class RecoverableSetbackTest(unittest.TestCase):
    def setUp(self):
        self.p = policy(67)
        self.a = self.p.actor
        self.assertTrue(self.a.dynamic_setback)
        self.a.dynamic_setback = True
        self.p.get_action(observation(2, 4))
        self.base = self.p.baseline
        self.r = self.a.response

    def band(self):
        return self.a._night_setback_band(self.base, 294., 297.)

    def test_room_gain_and_recovery_deadline(self):
        unit = self.base.ahus[0]
        self.a.slices[id(unit)] = slice(0, 2)
        self.a.areas[id(unit)] = np.array([0.5, 0.5])
        self.r.gain = np.array([0.02, 0.5])
        temp = np.array([293., 293.])
        self.r.material_forecast = (temp, temp)
        self.assertIsNone(self.a.hours_until_next_occupancy)
        self.assertEqual(self.a.weekday_recovery_hours, 2.)
        early = self.band()
        self.a.weekday_recovery_hours = 1.25
        low, high = self.band()
        self.assertGreater(low[0], 294 - 14)
        self.assertLess(high[0], 297 + 14)
        self.assertGreater(low[0], low[1])
        self.assertLess(high[0], high[1])
        self.assertGreater(low[0], early[0][0])
        self.assertLess(high[0], early[1][0])

    def test_forecast_drift_and_material_fallback(self):
        temp = np.array([294.])
        self.r.gain[:] = 0.02
        self.r.material_forecast = (temp, temp)
        original = self.band()
        self.r.wall_forecast = (temp, temp - 0.1)
        self.assertGreater(self.band()[0][0], original[0][0])
        self.r.wall_forecast = (temp, temp + 0.1)
        self.assertLess(self.band()[1][0], original[1][0])
        self.r.wall_forecast = None
        np.testing.assert_array_equal(self.band(), original)

    def test_tank_and_shared_flow_limit(self):
        temp = np.array([294.])
        self.r.gain[:] = 0.02
        self.r.material_forecast = (temp, temp)
        self.a.instant_boiler = False
        self.a.ctx_tank = 350.
        original = self.band()
        self.a.ctx_tank = 310.
        self.assertGreater(self.band()[0][0], original[0][0])
        self.a.ctx_tank = 350.
        self.a.hvac_id.max_flow_m3_s[0] = 0.2
        low, high = self.band()
        self.assertGreater(low[0], original[0][0])
        self.assertLess(high[0], original[1][0])

    def test_weak_rooms_are_paced_in_both_directions(self):
        self.r.gain[:] = 0.001
        for temp, expected in [(282., 282. + 12. / 23), (309., 309. - 12. / 23)]:
            self.r.material_forecast = (np.array([temp]), np.array([temp]))
            low, high = self.band()
            self.assertAlmostEqual(low[0] if temp < 294 else high[0], expected)
        self.r.wall_forecast = (np.array([294.]), np.array([np.nan]))
        guarded = self.band()
        self.a.dynamic_setback = False
        np.testing.assert_array_equal(guarded, self.band())

    def test_schedule_and_occupancy_guards(self):
        bad = observation(2, 4)
        bad[2:4] = 0
        for obs in [bad, observation(6, 4), observation(2, 2), observation(2, 4, people=1),
                    observation(2, 4, now=True), observation(2, 5, soon=True)]:
            self.a.dynamic_setback = True
            self.p.get_action(obs)
            self.r.gain[:] = 0.02
            dynamic = self.band()
            self.a.dynamic_setback = False
            np.testing.assert_array_equal(dynamic, self.band())

    def test_monday_opening_after_weekend(self):
        self.p.get_action(observation(0, 4, temp=294))
        self.assertEqual(self.a.hours_until_next_occupancy, 2.)
        self.r.material_forecast = (np.array([294.]), np.array([294.]))
        self.r.gain[:] = 0.02
        self.assertGreater(self.band()[0][0], 294 - 14)
        self.a.reset()
        self.assertIsNone(self.a.weekday_recovery_hours)

    def test_occupied_exposure_excludes_unoccupied_and_boundary_values(self):
        from Co_Kaggle.g8.submissions.compare_v67 import EmergencyAudit

        audit = EmergencyAudit()
        rooms = {i: SimpleNamespace(average_occupancy=n, zone_air_temperature=t)
                 for i, (n, t) in enumerate([(0, 277), (1, 291), (1, 292), (2, 298.5), (1, 299)])}
        audit.record_rooms(SimpleNamespace(zone_reward_infos=rooms), (294, 297))
        self.assertEqual((audit.occupied, audit.occupied_cold, audit.occupied_hot), (4, 1, 1))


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
        self.actor.dynamic_setback = False  # Isolate the perimeter timing experiment.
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

    def test_shared_wall_lengths_use_receiver_area_and_skip_doors(self):
        # Left room has two floor cells, right has one. Their one contact
        # must be normalized after reordering the two rooms into AHU order.
        grid = self.meta["zone_map"]
        grid[2, 6] = self.plan[2, 6] = 1
        for transpose in (False, True):
            self.meta.update(zone_map=grid.T if transpose else grid,
                             floor_plan=self.plan.T if transpose else self.plan)
            self.actor._room_areas(self.base, self.zones)
            np.testing.assert_array_equal(self.actor.shared_walls, [[0, 1], [.5, 0]])
        self.plan[2, 4] = 0
        self.actor._room_areas(self.base, self.zones)
        np.testing.assert_array_equal(self.actor.shared_walls, np.zeros((2, 2)))

    def test_heat_flows_toward_colder_rooms_and_across_ahus(self):
        wall_model = self.actor.apply.__globals__["WallExchange"]
        walls = wall_model(np.array([.5, 0., 0.]),
                           np.array([[0, .1, 0], [.2, 0, .1], [0, .1, 0]]))
        t = np.array([290., 300., 295.])
        outside = np.full(3, 280.)
        ext, adj = walls.features(t, outside)
        np.testing.assert_allclose(ext, [-5., 0., 0.])
        np.testing.assert_allclose(adj, [1., -2.5, .5])
        group = slice(1, 3)
        candidates = np.array([[300., 295.], [292., 299.]])
        actual = walls.drift(candidates, 280., group, t)
        expected = [walls.drift(np.r_[290., row], outside)[group] for row in candidates]
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(walls.drift(outside, outside), 0, atol=1e-12)

    def test_wall_learning_uses_only_previous_predictions_and_respects_skip(self):
        wall_model = self.actor.apply.__globals__["WallExchange"]
        walls = wall_model(np.array([.1]), np.zeros((1, 1)))
        t = np.array([290.])
        outside = np.array([270.])
        scale = np.ones(1)
        first = walls.predict(t, t, outside, scale, False)
        self.assertLess(first[0], t[0])
        np.testing.assert_array_equal(walls.regret, 0)
        walls.predict(t, t, outside, scale, True)
        np.testing.assert_array_equal(walls.regret, 0)
        np.testing.assert_array_equal(walls.rates, .04)
        walls.predict(t, t, outside, scale, False)
        self.assertLess(walls.rates[0, 0], .04)
        self.assertGreater(walls.weights[0, 0], walls.weights[1, 0])
        np.testing.assert_allclose(walls.weights.sum(axis=0), 1.)

    def test_control_selection_and_missing_plan(self):
        grid = np.ones((5, 5), dtype=np.int32)
        grid[1:4, 1:4] = 0
        for control, available in ((False, True), (True, True), (True, False)):
            p = policy(67)
            p.actor.geometry_control = control
            p.baseline.building_meta_data.update(zone_map=grid, floor_plan=grid if available else None)
            p.get_action(observation(0, 3, 295))
            response = p.actor.response
            self.assertEqual(response.wall_forecast is not None, available)
            if available:
                self.assertLess(response.wall_forecast[0][0], response.material_forecast[0][0])
            selected = response.wall_forecast if control and available else response.material_forecast
            np.testing.assert_array_equal(response.prev_current, selected[0])

    def test_horizon_excludes_only_rooms_with_intervening_commands(self):
        from Co_Kaggle.g8.submissions.compare_v67 import forecast_errors

        records = [(np.zeros(2), np.zeros(2, dtype=bool), np.ones((2, 4, 2))) for _ in range(13)]
        records[1][1][0] = True
        errors = forecast_errors(records)
        # At 5 minutes the pending command is already modeled. Room 0 is
        # excluded only for longer forecasts originating at step zero.
        np.testing.assert_array_equal(errors[:, 0], [24, 19, 13, 1])
        np.testing.assert_array_equal(errors[:, 1], errors[:, 0])


class EmergencyPreventionTest(unittest.TestCase):
    def setUp(self):
        self.p = policy(67)
        self.actor = self.p.actor
        self.p.get_action(observation(1, 10, 296, True, True, 1))

    def risk(self, current, idle, active=(True,), service=True, high=297.):
        return self.actor._emergency_risk(
            np.asarray(current), np.asarray(idle), np.asarray(active), 294., high, service
        )

    def test_existing_thresholds_and_mixed_current_violations(self):
        self.assertEqual(self.risk([292.], [298.8]), (False, False))
        self.assertEqual(self.risk([298.5], [299.]), (False, True))
        self.assertEqual(self.risk([298.6], [299.]), (True, True))
        self.assertEqual(self.risk([298.6], [299.], service=False), (False, False))
        self.assertTrue(self.risk([292.1, 299.1], [295., 295.], [True, True])[0])
        self.assertTrue(self.risk([291.9, 299.1], [295., 295.], [True, True])[0])
        self.assertTrue(self.risk([294.], [294.], high=294.3)[0])

    def test_vacant_room_warning_and_current_limits(self):
        for extreme in [289., 302.]:
            self.assertEqual(self.risk([295.], [extreme], [False]), (False, True))
            self.assertEqual(self.risk([extreme], [295.], [False]), (True, False))
            self.assertEqual(self.risk([extreme], [extreme], [False], False), (False, False))

    def dispatch(self, current, idle):
        actor = self.actor
        unit = self.p.baseline.ahus[0]
        continuous, discrete = self.p.baseline._make_idle_actions()
        low, high = np.array([294.04]), np.array([296.96])
        gain = actor.response.gain
        before = actor.decisions.get("emergency_tail_safe", 0)
        air, intercept, _ = actor.dispatch(
            unit, 303., np.array([current]), (high - idle) / gain,
            (low - idle) / gain, low, high, continuous, discrete,
        )
        self.assertEqual(discrete[unit["run"]], 1)
        self.assertTrue(np.all(np.isfinite(continuous)))
        self.assertTrue(np.all(np.abs(continuous) <= 1.))
        return actor.decisions.get("emergency_tail_safe", 0) - before, (idle + gain * intercept) / (1 + gain * air)

    def test_normal_cooling_clears_forecast_warning(self):
        self.actor.prevent_emergencies = True
        calls, forecast = self.dispatch(296., 299.)
        self.assertEqual(calls, 0)
        self.assertLess(float(forecast[0]), 297.5)
        self.actor.prevent_emergencies = False
        self.assertEqual(self.dispatch(296., 299.)[0], 1)

    def test_infeasible_cooling_and_current_emergencies_still_escalate(self):
        self.actor.prevent_emergencies = True
        self.assertEqual(self.dispatch(296., 312.)[0], 1)
        self.assertEqual(self.dispatch(298.6, 299.)[0], 1)
        self.assertEqual(self.dispatch(291., 299.)[0], 1)

    def test_audit_counts_contiguous_episodes_by_unit_and_energy_once(self):
        from Co_Kaggle.g8.submissions.compare_v67 import EmergencyAudit

        audit = EmergencyAudit()
        result = SimpleNamespace(normalized_productivity_regret=-.01, agent_reward_value=-.02,
                                 electricity_energy_cost=2., natural_gas_energy_cost=3.)
        for units in ({1, 2}, {1}, set(), {1}):
            audit.record(units, result)
        self.assertEqual((audit.calls, audit.episodes, audit.emergency_steps), (4, 3, 3))
        self.assertEqual(audit.energy_during, 15.)
        self.assertAlmostEqual(audit.comfort, .024)

    def test_recovery_lead_applies_once_and_only_after_a_closure(self):
        p = policy(67)
        p.get_action(observation(0, 5, 285, False, True, 0))
        actor = p.actor
        actor.pre_steps = 10
        temp = np.array([285.])

        def target(enabled, hours, deep=False):
            actor.prevent_emergencies = enabled
            actor.hours_until_next_occupancy = hours
            actor.deep_weekend_setback = deep
            result = actor._pre_recovery_targets(270., temp, temp, slice(0, 1), p.baseline)
            return result[0][0]

        self.assertGreater(target(True, .25), target(False, .25))
        self.assertEqual(target(True, None), target(False, None))
        self.assertEqual(target(True, .25, True), target(False, .25, True))

    def test_prevention_default_changes_only_the_warning_in_weekday_sequence(self):
        reference, current = policy(53), policy(67)
        self.assertTrue(current.actor.prevent_emergencies)
        for obs in (observation(2, 22), observation(3, 4), observation(3, 5, soon=True)):
            expected, actual = reference.get_action(obs), current.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        warning = observation(3, 6, 291, now=True, soon=True, people=1)
        reference.get_action(warning)
        current.get_action(warning)
        self.assertEqual(reference.actor.decisions.get("emergency_tail_safe"), 1)
        self.assertEqual(current.actor.decisions.get("forecast_handled_by_mpc"), 1)
        self.assertNotIn("emergency_tail_safe", current.actor.decisions)
