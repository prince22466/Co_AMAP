"""Checks for diagnostic-only physical-unit energy integration."""

from types import SimpleNamespace as Record
import unittest

from .energy_meter import SimulatorEnergy


def interval(sec, **meters):
    return Record(start_timestamp=Record(seconds=12, nanos=500_000_000),
                  end_timestamp=Record(seconds=12 + sec, nanos=500_000_000), **meters)


class SimulatorEnergyTests(unittest.TestCase):
    def test_device_split_actual_duration_and_scorer_signs(self):
        meters = SimulatorEnergy()
        equipment = dict(
            air_handler_reward_infos={"ahu": Record(blower_electrical_energy_rate=1200,
                                                     air_conditioning_electrical_energy_rate=-2400)},
            boiler_reward_infos={"boiler": Record(natural_gas_heating_energy_rate=3600,
                                                  pump_electrical_energy_rate=600)},
            heat_pump_reward_infos={"hp": Record(electricity_heating_energy_rate=-1800,
                                                pump_electrical_energy_rate=-600)},
        )
        meters.update(interval(300, **equipment))
        meters.update(interval(150, **equipment))
        totals = meters.report()
        for key, expected in (("gas_boiler", .45), ("ashp", .225), ("hydronic_pump", .15),
                              ("chiller_ac", .30), ("fan", .15), ("electric_total", .825)):
            self.assertAlmostEqual(totals[key], expected, msg=key)

    def test_empty_available_category_is_zero_but_missing_is_unknown(self):
        meters = SimulatorEnergy()
        meters.update(interval(300, air_handler_reward_infos={"ahu": Record(blower_electrical_energy_rate=1200)},
                               boiler_reward_infos={}))
        self.assertEqual(meters.report(), {"gas_boiler": 0.0, "ashp": None,
                                          "hydronic_pump": None, "chiller_ac": None,
                                          "fan": 0.1, "electric_total": None})
        meters.update(interval(0, air_handler_reward_infos={}, boiler_reward_infos={},
                               heat_pump_reward_infos={}))
        self.assertTrue(all(v is None for v in meters.report().values()))


if __name__ == "__main__":
    unittest.main()

