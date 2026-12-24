import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from terminal import snapshot, zone_state
from pair_terminal import differences


def thermal():
    plant={'heat_source':'Boiler','tank_present':True,'tank_K':327.,'sensible_inventory_kwh_above_294K':
      {'cvs':40.,'interior_mass':50.,'tank':60.,'reference_k':294.,'cvs_kwh_per_k_uniform':2.,'interior_mass_kwh_per_k_uniform':3.,'tank_kwh_per_k':1.}}
    return {'terminal_wrapper_sha256':'test','inventory_code_sha256':'test','benchmark_sha256':'test','last_utc':'e','start':copy.deepcopy(plant),'end':plant,'last_rooms':{'z':{'temp_K':294.,'occupants':0.,'lower_K':291.,'upper_K':295.}}}


class T(unittest.TestCase):
    def test_inventory_and_room_delta_sign(self):
        a,b=thermal(),thermal(); b['end']['sensible_inventory_kwh_above_294K']['tank']-=2.
        b['last_rooms']['z']['temp_K']+=3.
        out=differences(a,b)
        self.assertEqual(out['tank_stored_heat_shortfall_kwh'],2.)
        self.assertEqual(out['candidate_minus_base_last_room_K'],{'z':3.})
    def test_mismatch_initial(self):
        a,b=thermal(),thermal(); b['start']['tank_K']+=1
        with self.assertRaises(ValueError): differences(a,b)
    def test_mismatched_comfort_targets(self):
        a,b=thermal(),thermal(); b['last_rooms']['z']['lower_K']-=1
        with self.assertRaises(ValueError): differences(a,b)
    def test_ashp_no_fake_storage(self):
        class AirSourceHeatPump:
            @property
            def supply_water_temperature_sensor(self): raise AssertionError('Do not poll sensor')
        plant=AirSourceHeatPump()
        env=SimpleNamespace(building=SimpleNamespace(simulator=SimpleNamespace(hvac=SimpleNamespace(hot_water_system=SimpleNamespace(_heat_source=plant)))))
        s=snapshot(env);self.assertIsNone(s['tank_K']);self.assertFalse(s['tank_present'])
    def test_unknown_plant_fails_closed(self):
        env=SimpleNamespace(building=SimpleNamespace(simulator=SimpleNamespace(hvac=SimpleNamespace(hot_water_system=SimpleNamespace(_heat_source=object())))))
        with self.assertRaises(RuntimeError): snapshot(env)
    def test_zone_state_includes_empty(self):
        v=SimpleNamespace(zone_air_temperature=294.,average_occupancy=0.,heating_setpoint_temperature=290.,cooling_setpoint_temperature=299.)
        self.assertEqual(zone_state(SimpleNamespace(zone_reward_infos={'z':v}))['z']['temp_K'],294.)

if __name__=='__main__':unittest.main()
