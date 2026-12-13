"""Model recurrence, conservative gating, export and gateway checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest

import numpy as np

from ..common.simulator import load_controller
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as v40
from ..p10.model import ZoneResponse
from .checkpoint import load_policy
from .export import export
from .evaluate import Meter


class HorizonTest(unittest.TestCase):
    def test_exact_v40_recurrence_and_nonmutation(self):
        x, free, gain, air, intercept = map(np.array, ([296., 297.], [295., 298.],
                                                       [.4, .5], [.1, .2], [30., 58.]))
        out, next_free = load_policy().advance(x, free, gain, air, intercept)
        power = intercept - air * out
        np.testing.assert_allclose(out, free + gain * power)
        np.testing.assert_allclose(next_free, out + ZoneResponse.MEMORY * (out - x) - gain * power)
        np.testing.assert_array_equal(x, [296., 297.])

    def test_unknown_occupancy_or_startup_exact_v40(self):
        rng = np.random.default_rng(42)
        b0, b1 = base(), base()
        a0, a1 = v40(), load_policy()
        for _ in range(120):
            obs = [1, 0, *rng.normal(296, 1, 2), rng.uniform(260, 317)]
            p, q = a0.apply(b0, obs, {}), a1.apply(b1, obs, {})
            for key in p:
                np.testing.assert_array_equal(p[key], q[key])
        self.assertEqual(a1.coast + a1.trim, 0)

    def test_mixed_load_falls_back(self):
        b0, b1 = base(), base()
        a0, a1 = v40(), load_policy()
        for a, b in ((a0, b0), (a1, b1)):
            b.fields["num_occupants"] = 5
            a.baseline, a.day_steps, a.arrived = b, 13, True
            temperatures = np.array([293., 298.])
            a.response = ZoneResponse(temperatures, a.initial_gain(b, b.ahus[0]["zones"]))
        obs = [1, 0, 293., 298., 302., 2.]
        p, q = a0.apply(b0, obs, {}), a1.apply(b1, obs, {})
        for key in p:
            np.testing.assert_array_equal(p[key], q[key])

    def test_one_step_saving_is_not_a_one_hour_saving(self):
        # On this fixed trajectory the one-step gate takes reduced cooling.
        # The multi-step gate must reject it, preserving V40's current action.
        b = base()
        x = np.array([296.77135325, 295.48917907])
        free = np.array([296.94432209, 295.80349663])
        g = np.full(2, 0.39)
        low, high = np.full(2, 294.1), np.full(2, 296.9)
        lower = (low - free) / g
        demand = np.clip(0., lower, (high - free) / g)

        results = []
        for horizon in (1, 12):
            actor = load_policy(horizon=horizon)
            actor.baseline = b
            actor.eligible = True
            actor.response = ZoneResponse(x, g.copy())
            unit = b.ahus[0]
            actor.initial_gain(b, unit["zones"])
            commands, flags = b._make_idle_actions()
            actor.dispatch(unit, 312.7623086961, x, demand, lower, low, high, commands, flags)
            results.append((commands, flags, actor.trim))
        first, full = results
        self.assertEqual((first[2], full[2]), (1, 0))
        self.assertGreater(first[0][1], full[0][1])
        np.testing.assert_array_equal(np.delete(first[0], 1), np.delete(full[0], 1))
        np.testing.assert_array_equal(first[1], full[1])

    def test_meter_counts_signed_cooling_and_occupied_degree_hours(self):
        meter = Meter()
        stamp = lambda seconds: Record(seconds=seconds, nanos=0)
        meter.update(Record(
            start_timestamp=stamp(10), end_timestamp=stamp(310),
            air_handler_reward_infos={"ahu": Record(blower_electrical_energy_rate=1200.,
                                                      air_conditioning_electrical_energy_rate=-2400.)},
            boiler_reward_infos={"hw": Record(natural_gas_heating_energy_rate=1200.,
                                               pump_electrical_energy_rate=0.)},
            heat_pump_reward_infos={},
            zone_reward_infos={"z": Record(average_occupancy=2., zone_air_temperature=293.,
                                             heating_setpoint_temperature=294.,
                                             cooling_setpoint_temperature=297.)}),
            Record(carbon_emitted=0.07))
        self.assertAlmostEqual(meter.metrics["electric_kwh"], 0.3)
        self.assertAlmostEqual(meter.metrics["gas_kwh"], 0.1)
        self.assertAlmostEqual(meter.metrics["carbon_kg"], 0.07)
        self.assertAlmostEqual(meter.metrics["occupied_person_degree_hours"], 1. / 6.)
        self.assertEqual(meter.metrics["worst_occupied_zone_k"], 1.)

    def test_export_is_repeatable_and_loadable(self):
        with TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / (name + ".ipynb") for name in ("a", "b")]
            export(a)
            export(b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(a.read_bytes(), Path(__file__).with_name("P14-prototype.ipynb").read_bytes())
            self.assertTrue(callable(load_controller(23, path=a)))


if __name__ == "__main__":
    unittest.main()
