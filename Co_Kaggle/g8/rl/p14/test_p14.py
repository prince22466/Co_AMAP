"""Model recurrence, conservative gating, export and gateway checks."""
import hashlib
import json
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
        obs = [1, 1, 293., 298., 302., 2.]
        p, q = a0.apply(b0, obs, {}), a1.apply(b1, obs, {})
        for key in p:
            np.testing.assert_array_equal(p[key], q[key])

    @staticmethod
    def dispatch(actor, x, free, gain, outside=300., *, eligible=True):
        baseline = base()
        unit = baseline.ahus[0]
        actor.baseline = baseline
        actor.eligible = eligible
        actor.response = ZoneResponse(x.copy(), gain.copy())
        actor.initial_gain(baseline, unit["zones"])
        low, high = np.full(2, 294.1), np.full(2, 296.9)
        lower = (low - free) / gain
        demand = np.clip(0., lower, (high - free) / gain)
        commands, flags = baseline._make_idle_actions()
        inputs = [x, demand, lower, low, high]
        snapshots = [v.copy() for v in inputs]
        result = actor.dispatch(unit, outside, *inputs, commands, flags)
        for actual, expected in zip(inputs, snapshots):
            np.testing.assert_array_equal(actual, expected)
        return commands, flags, result

    def test_one_step_saving_does_not_override_failed_recovery(self):
        # The second room would need reheat in the V40 recovery model.
        args = (np.array([294.21412, 294.88844]), np.array([297.23372, 294.70772]),
                np.array([.416959, .520631]), 297.0724)
        one, full = load_policy(horizon=1), load_policy()
        self.dispatch(one, *args)
        commands, flags, _ = self.dispatch(full, *args)
        reference, runs, _ = self.dispatch(v40(), *args)
        self.assertEqual(one.trim, 1)
        self.assertEqual(full.decisions, {"reference_recovery": 1})
        np.testing.assert_array_equal(commands, reference)
        np.testing.assert_array_equal(flags, runs)

    def test_rebalance_protects_ventilation_and_first_step_reserve(self):
        x, free, gain = np.array([296.90, 295.6]), np.array([297.3, 296.3]), np.full(2, .39)
        full = load_policy()
        commands, flags, (air, intercept, valve) = self.dispatch(full, x, free, gain)
        reference, runs, (old_air, _, _) = self.dispatch(v40(), x, free, gain)
        self.assertEqual(full.decisions, {"trim": 1})
        self.assertGreater(commands[1], reference[1])  # warmer SAT
        self.assertGreater(commands[2], reference[2])  # open only the warm room
        self.assertEqual(commands[4], reference[4])
        np.testing.assert_array_equal(commands[[0, 3, 5, 6, 7, 8]], reference[[0, 3, 5, 6, 7, 8]])
        np.testing.assert_array_equal(flags, runs)
        self.assertTrue(np.all(air >= old_air))
        np.testing.assert_array_equal(valve, 0.)
        temp, _ = full.advance(x, free, gain, air, intercept)
        self.assertAlmostEqual(temp[0], 296.88)
        self.assertGreaterEqual(temp.min(), 294.12)
        self.assertGreater(full.forecast, 0.)

    def test_thermal_coast_keeps_fan_and_no_chiller_or_reheat(self):
        actor = load_policy()
        x, free, gain = np.full(2, 294.3), np.array([296.96, 296.5]), np.full(2, .8)
        commands, flags, (air, intercept, valve) = self.dispatch(actor, x, free, gain, 297.)
        reference, runs, _ = self.dispatch(v40(), x, free, gain, 297.)
        self.assertEqual(actor.decisions, {"coast": 1})
        self.assertEqual(commands[1], 1.)  # 305 K; warmer than the incoming mixture
        np.testing.assert_array_equal(np.delete(commands, 1), np.delete(reference, 1))
        np.testing.assert_array_equal(flags, runs)
        self.assertEqual(flags[0], 1)
        np.testing.assert_array_equal(valve, 0.)
        np.testing.assert_allclose(intercept, air * (.7 * x.mean() + .3 * 297.))

    def test_handler_flow_cap_is_a_hard_veto(self):
        actor = load_policy()
        actor.MAX_FLOW_M3_S = .10
        args = (np.array([296.90, 295.6]), np.array([297.3, 296.3]), np.full(2, .39))
        actual, _, _ = self.dispatch(actor, *args)
        reference, _, _ = self.dispatch(v40(), *args)
        np.testing.assert_array_equal(actual, reference)
        self.assertEqual(actor.decisions, {"flow_or_load": 1})

    def test_does_not_trade_ventilation_for_a_lower_meter_reading(self):
        args = (np.array([296.90, 295.6]), np.array([297.9, 296.0]), np.full(2, .39))
        actor = load_policy()
        actual, _, _ = self.dispatch(actor, *args)
        reference, _, _ = self.dispatch(v40(), *args)
        np.testing.assert_array_equal(actual, reference)
        self.assertEqual(actor.decisions, {"net_cost": 1})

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

    def test_paired_release_receipt_and_physical_intervention(self):
        here = Path(__file__).parent
        receipt = json.loads((here / "results/rebalanced.json").read_text())
        for name, digest in receipt["inputs"]["p14_sha256"].items():
            path = here.parent / "common" / name if name == "residual_rollout.py" else here / name
            self.assertEqual(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), digest)
        rows = receipt["rows"]
        self.assertEqual(len(rows), 9)
        for ref, one, full in zip(rows[::3], rows[1::3], rows[2::3]):
            self.assertEqual([r["model"] for r in (ref, one, full)], ["v40", "greedy", "p14"])
            for key in ("scenario", "seed", "simulator_seeds", "steps", "mode", "occupied_zones"):
                self.assertEqual(ref[key], one[key])
                self.assertEqual(ref[key], full[key])
            self.assertTrue(full["comparison_actions_match"])
            self.assertEqual(ref["nonzero_zone_exposure"], full["nonzero_zone_exposure"])
        self.assertGreater(sum(r["trim"] for r in rows[2::3]), 0)
        probes = json.loads((here / "results/recovery.json").read_text())["rows"]
        triggered = [row for row in probes if "step" in row]
        self.assertEqual(len(triggered), 2)
        for row in triggered:
            self.assertGreaterEqual(row["min_first_room_flow_change_m3_s"], 0.)
            self.assertGreater(row["net_electric_kwh_saved"], 0.)
            self.assertEqual(row["net_person_degree_hours_saved"], 0.)

    def test_transfer_is_the_same_frozen_policy(self):
        results = Path(__file__).parent / "results"
        development = json.loads((results / "rebalanced.json").read_text())
        transfer = json.loads((results / "transfer.json").read_text())
        self.assertEqual(development["inputs"]["p14_sha256"], transfer["inputs"]["p14_sha256"])
        prior = {row["scenario"] for row in development["rows"]}
        self.assertEqual(len(transfer["rows"]), 9)
        for ref, full in zip(transfer["rows"][::3], transfer["rows"][2::3]):
            self.assertNotIn(full["scenario"], prior)
            self.assertEqual(full["mode"], "stock")
            self.assertEqual(full["steps"], 864)
            self.assertEqual(full["model"], "p14")
            self.assertEqual(ref["model"], "v40")
            self.assertTrue(full["comparison_actions_match"])
            for key in ("scenario", "seed", "simulator_seeds", "steps", "mode", "occupied_zones",
                        "nonzero_zone_exposure"):
                self.assertEqual(ref[key], full[key])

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
