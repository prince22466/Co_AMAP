"""Small protocol checks without needing the Smart Buildings simulator."""
from copy import deepcopy
import unittest

from . import compare, evaluate


def fake(arm, seed=184271):
    row = {
        "arm": arm, "case": "b2", "scenario": evaluate.CASES["b2"],
        "steps": evaluate.STEPS, "full_episode": False, "terminated": False,
        "truncated": False, "meter": "stock", "scenario_seed": 2,
        "config_sha256": "a", "runtime_and_controller_fingerprint": "b",
        "evaluator_sha256": "c", "simulator_seeds": {"occupancy": seed, "convection": seed+1},
        "mean_loss": 0.06, "loss_components": {"comfort": .01, "energy": .02, "carbon": .03},
        "phases": {},
        "boundaries": {},
    }
    for k, (start, end) in evaluate.PHASES.items():
        n = end-start+1
        row["phases"][k] = {
            "steps": n, "step_range_inclusive": [start, end],
            "controller_schedule_step_counts": {"scheduled": n},
            "utc_time_range": [str(start), str(end)],
            "score_sum": .06*n, "weighted_loss_components": row["loss_components"].copy(),
            "simulator_energy_kwh": {"gas_boiler": n*2., "ashp": 0., "hydronic_pump": 0.,
                                     "chiller_ac": 0., "fan": n*1., "electric_total": n*1.},
            "modeled_coil_net_kwh": n*1., "occupied_constraints": {"occupied_zone_steps": n},
            "actions_sha256": "00"*32, "reward_and_coil_sha256": "aa"*32,
        }
    for tick in evaluate.BOUNDARIES:
        row["boundaries"][str(tick)] = {
            "end_timestamp": str(tick), "cached_tank_temperature_k": 335.,
            "thermal_inventory_above_294k": {"cvs": 1., "interior_mass": -10., "tank": 2.},
            "room_temperature_metrics_vs_day_band": {"minimum_k": 292.},
        }
    return row


class ProtocolTest(unittest.TestCase):
    def test_validate_stable_noop(self):
        new = compare.validate(fake("candidate"), "b2", "candidate")
        ref = compare.validate(fake("p23"), "b2", "p23")
        pair = compare.pair(new, ref)
        self.assertEqual(pair["loss_fraction_reduction"], 0.)
        self.assertTrue(pair["phases"]["all"]["commands_match"])
        self.assertFalse(pair["terminal_shortfall_less_than_gas_saved"])

    def test_missing_phase_and_incorrect_energy(self):
        bad = fake("candidate")
        bad["phases"].pop("first_lead")
        with self.assertRaisesRegex(ValueError, "phases"):
            compare.validate(bad, "b2", "candidate")
        bad = fake("candidate")
        bad["phases"]["all"]["simulator_energy_kwh"]["gas_boiler"] += 1.
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            compare.validate(bad, "b2", "candidate")

    def test_mismatched_valid_seeds(self):
        with self.assertRaisesRegex(ValueError, "simulator_seeds"):
            compare.pair(fake("candidate", seed=10), fake("p23", seed=11))

    def test_pre_window_mismatch_and_terminal_debt(self):
        ref = fake("p23")
        new = deepcopy(ref)
        new["arm"] = "candidate"
        new["boundaries"][str(compare.FIRST_LEAD_TICK-1)]["cached_tank_temperature_k"] -= 1.
        with self.assertRaisesRegex(ValueError, "not exactly equal"):
            compare.pair(new, ref)

        new = fake("candidate")
        new["boundaries"][str(evaluate.STEPS)]["thermal_inventory_above_294k"] = {
            "cvs": 5., "interior_mass": -11., "tank": 0.
        }
        pair = compare.pair(new, ref)
        self.assertEqual(pair["terminal_gas_saving_less_thermal_shortfall_kwh"], -3.)

    def test_target_requires_all_four_conditions(self):
        ref = {"loss": .1, "energy": .04, "carbon": .04, "comfort": .02}
        good = {"loss": .079, "energy": .03, "carbon": .03, "comfort": .019}
        self.assertTrue(all(compare.gate(good, ref).values()))
        self.assertFalse(compare.gate({**good, "comfort": .021}, ref)["weighted_discomfort_no_higher"])
        self.assertFalse(compare.gate({**good, "energy": .04}, ref)["weighted_energy_lower"])


if __name__ == "__main__":
    unittest.main()
