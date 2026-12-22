"""V69 source, physical ledger, joint selection and default-fallback contracts."""
import unittest
from types import SimpleNamespace
import numpy as np

from .export import baseline, load_controller
from .v69_hooks import instrument
from Co_Kaggle.g8.submissions.test_v67_weekend import policy, observation


class BoilerPlanningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor_type = load_controller(69)['AdaptiveBuildingActor']

    def test_pinned_hook_rejects_missing_or_ambiguous_source(self):
        src = ''.join(baseline()['cells'][1]['source'])
        self.assertIn('self._v69_joint_first_step', instrument(src))
        for changed in ('', src + '\n' + src):
            with self.assertRaises(ValueError):
                instrument(changed)

    def test_lagged_tank_heat_and_stock_flow_meter_are_not_interchangeable(self):
        a = self.actor_type.__new__(self.actor_type)
        # Supply 300 K, water 310 K; water capacity 1 kW/K, air 0.1 kW/K.
        # The stock discharge cap (308.15 K) is more restrictive here.
        q, gas = a._v69_heat(.1, 1 / a.WATER, 300., 310.)
        self.assertAlmostEqual(q, .815)
        self.assertAlmostEqual(gas, .815 + 40.)
        # If water is colder than the discharge limit it sets the maximum instead.
        q, _ = a._v69_heat(.1, 1 / a.WATER, 300., 305.)
        self.assertAlmostEqual(q, .5)

    def test_interior_tank_temperature_can_reverse_the_gas_comparison(self):
        actor = self.actor_type.__new__(self.actor_type)
        air = np.array([[.15961117, .04980310], [.14731356, .02351818]])
        valves = np.array([[.09475137, .40939593], [.21079969, .26293440]])
        supply = np.array([[295.], [295.]])
        for tank in (310., 315.):
            _, bill = actor._v69_heat(air, valves, supply, tank)
            self.assertLess(bill[1].sum(), bill[0].sum())
        _, bill = actor._v69_heat(air, valves, supply, 311.5)
        self.assertGreater(bill[1].sum() - bill[0].sum(), .05)
        extra = actor._v69_peak_extra_gas(air, valves, supply, 310., 315., 0)
        self.assertEqual(extra[0], 0.)
        self.assertGreater(extra[1], .05)

    def test_joint_pump_depends_on_actual_concurrent_peak(self):
        power = self.actor_type._v69_pump_kw
        # A local 0.8→0.6 change cannot drop pressure below the peer's 0.9.
        self.assertAlmostEqual(power(.9, 1.5) / power(.9, 1.7), 1.5 / 1.7)
        self.assertNotAlmostEqual(power(.6, .6) / power(.8, .8), 1.5 / 1.7)

    def _joint_fixture(self, temp=296., alt_flow=.6):
        a = self.actor_type.__new__(self.actor_type)
        a._v69_plans = []
        a.instant_boiler, a.ctx_tank, a.ctx_now = False, 320., True
        a.ctx_empty = a.ctx_eod_off = False
        a.ctx_people = 2.
        a.decisions = {}
        a.hvac_id = SimpleNamespace(is_ashp=False, rate_obs_count=8,
                                    estimate_next_tank=lambda t, _: t + 0.5)
        unit = dict(pressure=0, supply=1, recirc=2, zones=[dict(damper=3)])
        def record():
            a._v69_record(unit, slice(0, 1), 0, np.array([1., 1.001]),
                          np.array([True, True]), np.array([305., 305.]),
                          np.array([.7, .7]), np.array([1., 1.]),
                          np.array([[.1], [.1]]), np.array([[.08], [.08]]),
                          np.array([[.8], [alt_flow]]), np.array([temp]),
                          np.array([temp]), np.array([.04]), 295., np.array([1.]), 294., 297.)
        return a, record

    def test_joint_substitution_encodes_one_actual_plan_not_two_local_pumps(self):
        a, record = self._joint_fixture()
        record()
        air, intercept = np.array([.08, .1]), np.array([24., 30.])
        valves, continuous = np.array([.8, .9]), np.zeros(4)
        a._v69_joint_first_step(air, intercept, valves, continuous)
        np.testing.assert_array_equal(valves, [.6, .9])
        np.testing.assert_allclose(continuous, [-.8, 1., .4, -.8])
        self.assertEqual(intercept[1], 30.)
        self.assertEqual(a.decisions['v69_joint_rerank'], 1)
        self.assertEqual(max(valves), .9)  # second handler still sets stock pressure

    def test_no_credit_for_cutting_water_if_cold_room_worsens(self):
        a, record = self._joint_fixture(temp=293.5, alt_flow=.001)
        record()
        air, intercept, valves = np.array([.08, .1]), np.zeros(2), np.array([.8, .9])
        a._v69_joint_first_step(air, intercept, valves, np.zeros(4))
        np.testing.assert_array_equal(valves, [.8, .9])
        self.assertNotIn('v69_joint_rerank', a.decisions)

    def test_unsupported_states_do_not_record(self):
        for attr, value in [('instant_boiler', None), ('instant_boiler', True),
                            ('ctx_tank', np.nan), ('ctx_people', 0.)]:
            a, record = self._joint_fixture()
            setattr(a, attr, value)
            record()
            self.assertFalse(a._v69_plans)
        for attr, value in [('is_ashp', True), ('rate_obs_count', 0)]:
            a, record = self._joint_fixture()
            setattr(a.hvac_id, attr, value)
            record()
            self.assertFalse(a._v69_plans)

    def test_full_policy_reranks_actual_candidates_after_causal_warmup(self):
        # Synthetic observations (not a simulator score). No injection of
        # model state or actions: both actual policies must identify lag first.
        meta = policy(67).building_meta_data
        meta['n_continuous_action'] = 11
        for room in (2, 3):
            meta['zone_action_indices'][f'VAV_{room}'] = {
                'supply_air_damper_percentage_command': 5 + 2 * (room - 1),
                'reheat_valve_percentage_command': 6 + 2 * (room - 1)}
            meta['observation_field_names'].insert(5 + room, f'VAV_{room}_zone_air_temperature_sensor')
            meta['ahu_zone_assignments']['ahu_1'].append(f'room_{room}')
        old, new = (load_controller(v)['TransferPolicy'](meta, None) for v in (67, 69))
        start = np.array([293.97040669, 297.18302911, 294.35841306])
        slope = np.array([-.06998464, .04877690, -.01744314])
        for tick in range(7):
            base = observation(1, 9 + tick / 12., now=True, soon=True, people=2)
            obs = np.r_[base[:4], 282.58595832, 311.57115573 + tick * .2,
                        start + tick * slope, base[-3:]].astype(np.float32)
            ref, got = old.get_action(obs), new.get_action(obs)
            np.testing.assert_array_equal(ref['discrete_action'], got['discrete_action'])
            if tick < 6:
                np.testing.assert_array_equal(ref['continuous_action'], got['continuous_action'])
        self.assertEqual(new.actor.decisions.get('v69_joint_rerank'), 1)
        self.assertAlmostEqual(ref['continuous_action'][0], -1.)
        self.assertAlmostEqual(got['continuous_action'][0], -.8, places=5)
        self.assertLess(got['continuous_action'][4], ref['continuous_action'][4])

    def test_fallback_matches_v67_gateway_actions(self):
        old = policy(67)
        new = load_controller(69)['TransferPolicy'](old.building_meta_data, None)
        for t in range(10):
            # tank=350: compare both physical command arrays on the ordinary path.
            obs = observation(2, 8 + t / 12., 293.8, now=True, soon=True, people=1)
            ref, got = old.get_action(obs), new.get_action(obs)
            for key in ref:
                np.testing.assert_array_equal(ref[key], got[key])


if __name__ == '__main__':
    unittest.main()
