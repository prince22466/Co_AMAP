"""Pure policy-boundary checks; no simulator and no heldout data."""
import math,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

class Parent:
    def reset(self):pass
    def _water_supply_command(self,b,peak,o,t,tank,now,soon):return 1. if peak>0 else self.native
scope={'AdaptiveBuildingActor':Parent,'math':math,'np':np}
exec(Path(__file__).with_name('tank_hold.py').read_text(),scope)
A=scope['AdaptiveBuildingActor']
class Tests(unittest.TestCase):
    def make(self):
        a=A();a.reset();a.native=-1.;a._tank_hold_tick=420;a._tank_hold_abs=420
        a._tank_hold_days={1:[True,True,False]};a._tank_hold_rates=[.5]*3
        a.hvac_id=SimpleNamespace(is_ashp=False);a.instant_boiler=False
        a.previous_tank=348.5;a.last_tank_cmd=310.;a.ctx_hod=11.;a.hours_until_next_occupancy=None
        b=SimpleNamespace(morning=6.,evening=19.);return a,b
    def command(self,a,b,peak=0.,tank=348.):return a._water_supply_command(b,peak,[280.],np.array([294.]),tank,True,True)
    def test_retains_already_stored_heat_without_raising(self):
        a,b=self.make();v=self.command(a,b);self.assertGreater(v,-1.);self.assertLessEqual(330+20*v,348.);self.assertEqual(a.tank_hold_steps,1)
    def test_active_heating_unchanged(self):
        a,b=self.make();self.assertEqual(self.command(a,b,peak=.1),1.);self.assertEqual(a.tank_hold_steps,0)
    def test_native_hold_or_heating_not_reduced(self):
        a,b=self.make();a.native=.99;self.assertEqual(self.command(a,b),.99)
    def test_no_prior_heat_evidence_fallback(self):
        a,b=self.make();a._tank_hold_days={1:[True,False,False]};self.assertEqual(self.command(a,b),-1.)
    def test_no_supported_slew_fallback(self):
        a,b=self.make();a._tank_hold_rates=[];self.assertEqual(self.command(a,b),-1.)
    def test_unsupported_plant_fallback(self):
        a,b=self.make();a.hvac_id.is_ashp=True;self.assertEqual(self.command(a,b),-1.);a.hvac_id.is_ashp=False;a.instant_boiler=True;self.assertEqual(self.command(a,b),-1.)
    def test_missing_sensor_fallback(self):
        a,b=self.make();self.assertEqual(self.command(a,b,tank=float('nan')),-1.);a.previous_tank=float('nan');self.assertEqual(self.command(a,b),-1.)
    def test_no_subzero_inventory_action(self):
        a,b=self.make();a.previous_tank=310.;self.assertEqual(self.command(a,b,tank=310.),-1.)
    def test_stale_heat_history_fallback(self):
        a,b=self.make();a._tank_hold_abs=8*288+132;self.assertEqual(self.command(a,b),-1.)
if __name__=='__main__':unittest.main()
