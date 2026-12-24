"""Strict recovery-window ablation never activates a previously idle AHU."""
import math,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
class Native:
 def _pre_recovery_targets(self,*args):return self.native
 def _night_setback_band(self,*args):return self.native
d={'AdaptiveBuildingActor':Native,'np':np,'math':math}
exec(Path(__file__).with_name('timing.py').read_text(),d)
Actor=d['AdaptiveBuildingActor']
class TestTiming(unittest.TestCase):
 def setUp(self):
  self.o=Actor();self.o.hours_until_next_occupancy=.75
  self.o.response=SimpleNamespace(gain=np.array([.5,.5]))
  self.idle=np.array([284.,288.]);self.unit=SimpleNamespace(comfort=(294.,298.))
  self.args=(250.,self.idle,self.idle,slice(None),self.unit)
  self.o._jr_low=lambda *args:(_ for _ in ()).throw(AssertionError('unexpected planning outside active recovery'))
 def test_never_initiates_unplanned_heat(self):
  self.assertIs(Actor._night_setback_band,Native._night_setback_band)
  for incumbent in [None,(self.idle,self.idle+1.,False),(self.idle-.2,self.idle-.1,False),(self.idle+.02,self.idle+1.,False),(self.idle+1.,self.idle+2.,True)]:
   self.o.native=incumbent;self.assertIs(self.o._pre_recovery_targets(*self.args),incumbent)
 def test_can_retime_active_heating_without_inverting_bounds(self):
  self.o.native=(self.idle+.2,self.idle+1.,False)
  self.o._jr_low=lambda sl,cur,idle,out,h,lo,low:low+.1
  low,high,flush=self.o._pre_recovery_targets(*self.args)
  np.testing.assert_array_equal(low,self.idle+.2+.1);self.assertTrue(np.all(low<=high));self.assertFalse(flush)
if __name__=='__main__':unittest.main()
