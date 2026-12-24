"""Pure deterministic fixture for physical/official tank label capture."""
import math
from datetime import timedelta
from types import SimpleNamespace
import unittest
import numpy as np
from tank_physical_capture import TankPhysicalCapture,SCALAR_KEYS,ROOM_KEYS

class FakeBoiler:
    _has_tank=True
    _water_capacity=1.5
    _tank_length=2.
    _tank_radius=.5
    _insulation_thickness=.06
    _insulation_conductivity=.067
    _convection_coefficient=5.6
    _current_temperature=310.5
    _supply_water_temperature_setpoint=350.
    _step_tank_temperature_change=2.5
    _last_step_duration=timedelta(seconds=300)
    def __init__(self):self.calls=0
    @property
    def supply_water_temperature_sensor(self):
        raise AssertionError('Mutable physical sensor must not be read')
    def compute_thermal_energy_rate(self,return_water_temp,outside_temp,total_flow_rate):
        self.calls+=1
        T=max(self._supply_water_temperature_setpoint,return_water_temp)
        shell=(2*math.pi*self._tank_length*max(0.,T-outside_temp)/
          (math.log((self._tank_radius+self._insulation_thickness)/self._tank_radius)/self._insulation_conductivity+
            1./self._convection_coefficient/(self._tank_radius+self._insulation_thickness)))
        inventory=self._water_capacity*4180000.*self._step_tank_temperature_change/self._last_step_duration.total_seconds()
        return max(0.,4180000.*total_flow_rate*(T-return_water_temp)+shell+inventory)

class FakeVAV:
    def __init__(self,water,air,damper):
        self.water=water;self.flow_rate_demand=air;self.damper_setting=damper
        self.max_air_flow_rate=1.;self.air_handler=SimpleNamespace(recirculation=.6);self.calls=0;self.heat_W=0.
    def _reheat_flow_rate(self):return self.water
    def compute_reheat_energy_rate(self,supply_air_temp,input_water_temp):
        self.calls+=1
        return self.heat_W

class FakeHVAC:
    def __init__(self):
        self.hot_water_system=SimpleNamespace(_heat_source=FakeBoiler())
        self.vavs={'VAV1':FakeVAV(.00004,.1,.4),'VAV2':FakeVAV(.00006,.2,0.)}
    def get_zones_for_vav(self,id):return {'VAV1':['room_a'],'VAV2':['room_b']}[id]

def fixture():
    hvac=FakeHVAC()
    env=SimpleNamespace(building=SimpleNamespace(simulator=SimpleNamespace(hvac=hvac)))
    return env,hvac.hot_water_system._heat_source,hvac.vavs

def info(native_W,pump=7.):
    return SimpleNamespace(start_timestamp=SimpleNamespace(seconds=0,nanos=0),
      end_timestamp=SimpleNamespace(seconds=300,nanos=0),
      boiler_reward_infos={'hws':SimpleNamespace(natural_gas_heating_energy_rate=float(np.float32(native_W)),pump_electrical_energy_rate=pump)})

class CaptureTests(unittest.TestCase):
    def test_exact_native_and_physical_ordered_ledger(self):
        e,p,vs=fixture()
        cap=TankPhysicalCapture(e,['room_b','room_a'])
        cap.before_step(310.5)
        for v in vs.values():
            v.heat_W=4180000.*v.water*(310.5-300.)
            self.assertEqual(v.compute_reheat_energy_rate(290.,310.5),v.heat_W)
        p._current_temperature=313.
        official=p.compute_thermal_energy_rate(300.,280.,.0001)
        result=cap.after_step(info(official))
        self.assertEqual(set(result),set(SCALAR_KEYS)|set(ROOM_KEYS))
        self.assertEqual(result['physical_tank_pre_K'],310.5)
        self.assertEqual(result['physical_tank_post_K'],313.)
        self.assertEqual(result['physical_room_raw_coil_W'][0],vs['VAV2'].heat_W)
        self.assertEqual(result['physical_room_delivered_coil_W'][0],0.)
        self.assertAlmostEqual(result['physical_water_balance_error_W'],0.)
        self.assertAlmostEqual(result['physical_signed_inventory_delta_kwh'],cap.C*2.5)
        self.assertAlmostEqual(result['physical_source_heat_proxy_kwh'],result['physical_raw_coil_kwh']+result['physical_shell_kwh']+result['physical_signed_inventory_delta_kwh'])
        self.assertGreater(result['official_minus_physical_proxy_kwh'],0.)
        self.assertAlmostEqual(result['official_native_thermal_meter_kwh'],official/12000.)
        self.assertEqual(p.calls,1);self.assertEqual([v.calls for v in vs.values()],[1,1])
        cap.restore()

    def test_cooling_release_floor_not_extra_measured_sink(self):
        e,p,vs=fixture()
        p._current_temperature=310.;p._supply_water_temperature_setpoint=310.
        p._step_tank_temperature_change=0.
        cap=TankPhysicalCapture(e,['room_a','room_b']);cap.before_step(310.)
        for v in vs.values():
            v.heat_W=4180000.*v.water*(310.-315.)
            v.compute_reheat_energy_rate(330.,310.)
        official=p.compute_thermal_energy_rate(315.,320.,.0001)
        result=cap.after_step(info(official))
        self.assertLess(result['physical_raw_coil_kwh'],0.)
        self.assertEqual(result['physical_source_heat_proxy_kwh'],0.)
        self.assertAlmostEqual(result['physical_floor_cooling_release_residual_kwh'],-result['physical_raw_coil_kwh'])
        self.assertEqual(result['official_native_thermal_meter_kwh'],0.)
        cap.restore()

    def test_mismatch_and_missing_call_fail_closed(self):
        e,p,vs=fixture()
        cap=TankPhysicalCapture(e,['room_a','room_b'])
        with self.assertRaises(ValueError):cap.before_step(312.)
        cap.before_step(310.5)
        vs['VAV1'].compute_reheat_energy_rate(290.,310.5)
        q=p.compute_thermal_energy_rate(300.,280.,.0001)
        with self.assertRaisesRegex(ValueError,'missing native coil'):cap.after_step(info(q))
        cap.restore()

    def test_post_tank_cannot_replace_coil_pre_tank(self):
        e,p,vs=fixture()
        cap=TankPhysicalCapture(e,['room_a','room_b']);cap.before_step(310.5)
        for v in vs.values():
            v.heat_W=4180000.*v.water*(313.-300.)
            v.compute_reheat_energy_rate(290.,313.)
        p._current_temperature=313.
        q=p.compute_thermal_energy_rate(300.,280.,.0001)
        with self.assertRaisesRegex(ValueError,'pre-coil physical tank changed'):cap.after_step(info(q))
        cap.restore()

if __name__=='__main__':unittest.main(verbosity=2)
