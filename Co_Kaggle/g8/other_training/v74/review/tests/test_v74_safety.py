"""Focused V74 optional-forecast and plant-map regression tests; fictional public observations."""
import os,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_planner as t
D=Path(__file__).parent
ORIGINAL=Path(os.environ['V74_ORIGINAL_NOTEBOOK'])
REVIEWED=Path(os.environ['V74_REVIEWED_NOTEBOOK'])
def owning(actor,method):return next(k for k in type(actor).__mro__ if method in k.__dict__)
def assert_legal(a):assert t.action_space().contains(a)
class SafetyReviewTests(unittest.TestCase):
 def test_valid_gateway_parity_healthy(self):
  with t.gateway(ORIGINAL,'before') as a,t.gateway(REVIEWED,'after') as b:
   water=350.
   for tick in range(4*288):
    x=t.obs(tick,water=water,room1=292.5)
    old=t.call(a,x.copy(),tick==0);new=t.call(b,x.copy(),tick==0)
    t.parity(old,new);water=330.+20.*float(new['continuous_action'][3])
   self.assertTrue(b[0]._policy.baseline._v73_complete_mapping)
   self.assertGreater(b[0]._policy.v73_planner_statistics.get('supported_calls',0),0)
 def test_plant_alias_raw_integer_cast_abstains(self):
  for field,index,value in [('pressure_indices',0,0),('pressure_indices',1,3),('temp_indices',0,0.5),('temp_indices',0,False),('temp_indices',0,'0')]:
   meta=t.metadata();meta[field][index]=value
   with self.subTest(field=field,value=value),patch.object(t,'metadata',lambda:meta),t.gateway(REVIEWED,'map') as g:
    water=350.
    for tick in range(4*288):
     x=t.obs(tick,water=water,room1=292.5);new=t.call(g,x,tick==0);assert_legal(new)
     water=330.+20.*float(new['continuous_action'][3]);p=g[0]._policy
     self.assertIsNone(p.get_planning_intent())
    self.assertFalse(p.baseline._v73_complete_mapping)
    self.assertEqual(p.v73_planner_statistics.get('supported_calls',0),0)
    self.assertEqual(p.v73_planner_statistics.get('rx_post_evaluated',0),0)
    self.assertEqual(p.v73_planner_statistics.get('rx_pre_evaluated',0),0)
    self.assertEqual(p.v73_planner_statistics.get('day_first_eligible_window',0),0)
 def test_forecast_exception_exact_predecessor_gateway(self):
  # Both arms have identical call history. At the two first day-1 recovery
  # boundaries, disable only optional recovery in one arm and inject a
  # learned forecast exception in the other. The actual legal action agrees.
  with t.gateway(REVIEWED,'fault') as a,t.gateway(REVIEWED,'control') as b:
   water=350.;caught=[]
   for tick in range(145):
    x=t.obs(tick,water=water,room1=292.5)
    if tick==60 or (tick>=72 and len(caught)<2):
     ca=owning(a[0]._policy.actor,'_dayrx_coast');cb=owning(b[0]._policy.actor,'_dayrx_ready')
     with patch.object(ca,'_dayrx_coast',side_effect=ValueError('fictional bad forecast')),patch.object(cb,'_dayrx_ready',return_value=False):
      old=t.call(b,x.copy());new=t.call(a,x.copy());t.parity(old,new)
      actor=a[0]._policy.actor
      if actor._v73_planner_diag.get('rx_optional_failure',0):
       self.assertEqual(actor._v73_planner_diag['rx_optional_failure'],1)
       self.assertTrue(actor._dayrx_failed);self.assertIsNone(getattr(actor,'_day_first',None));caught.append(tick)
    else:
     old=t.call(b,x.copy(),tick==0);new=t.call(a,x.copy(),tick==0);t.parity(old,new)
    water=330.+20.*float(new['continuous_action'][3]);assert_legal(new)
   self.assertEqual(len(caught),2,caught);self.assertEqual(caught[0],60);self.assertGreaterEqual(caught[1],72)
   self.assertFalse(a[0]._policy.actor._dayrx_failed)
 def test_nonfinite_or_inverted_learned_interval_abstains(self):
  with t.gateway(REVIEWED,'bad_interval') as g:
   for tick in range(60,64):t.call(g,t.obs(tick,water=350.),tick==60)
   actor=g[0]._policy.actor;r=actor.response
   sl=slice(0,2);current=r.last.copy();idle=current.copy()
   m=g[2].DAYRX['models']['2']
   for lo,hi in ((float('nan'),0.),(1.,-1.),(-float('inf'),0.)):
    with self.subTest(lo=lo,hi=hi),patch.dict(m,{'lo':lo,'hi':hi}):
     self.assertIsNone(actor._dayrx_coast(290.,current,idle,sl,2))
 def test_stale_room_plan_cleared_if_predecessor_forecast_failed(self):
  with t.gateway(REVIEWED,'stale') as g:
   t.call(g,t.obs(72),True);actor=g[0]._policy.actor
   methods=list(type(actor).__mro__);final=owning(actor,'_pre_recovery_targets');parent=methods[methods.index(final)+1]
   native=(np.array([294.,294.]),np.array([297.,297.]),False)
   current=np.array([292.,292.]);b=g[0]._policy.baseline
   # Previous valid plan was computed before the later per-AHU recovery failure.
   actor._day_first=(np.array([True,False]),np.array([False,False]),native[0],native[1]);actor._dayrx_failed=True
   with patch.object(parent,'_pre_recovery_targets',return_value=native):
    z=final._pre_recovery_targets(actor,290.,current,current,slice(0,2),b)
    self.assertIs(z,native);self.assertIsNone(actor._day_first)
   # Also clear an invalid room plan without losing the predecessor's bands.
   actor._dayrx_failed=False;actor._day_first=(1,2)
   with patch.object(parent,'_pre_recovery_targets',return_value=native):
    z=final._pre_recovery_targets(actor,290.,current,current,slice(0,2),b)
    self.assertIs(z,native);self.assertIsNone(actor._day_first)
 def test_second_ahu_shift_fault_no_partial_target_commit(self):
  with t.gateway(REVIEWED,'partial') as g:
   t.call(g,t.obs(72),True);actor=g[0]._policy.actor
   methods=list(type(actor).__mro__);shift=owning(actor,'_dayrx_allow_coast');prior=methods[methods.index(shift)+1]
   u,v={},{};base=types.SimpleNamespace(ahus=[u,v]);actor.ctx_outdoor=[290.,290.];actor.slices={id(u):slice(0,1),id(v):slice(1,2)}
   low=np.array([294.,294.]);high=np.array([297.,297.]);current=np.array([291.5,291.5]);idle=current.copy()
   # first AHU coast modifies local copies, second fails; must return exact
   # untouched parent arrays rather than the partial first-AHU relaxation.
   with patch.object(prior,'_v73_plan_targets',return_value=(low,high)),patch.object(shift,'_dayrx_ready',return_value=True),patch.object(shift,'_dayrx_slack',return_value=9),patch.object(shift,'_dayrx_allow_coast',side_effect=[True,ValueError('second AHU')]):
    actor._dayrx_seen=False
    aa,bb=shift._v73_plan_targets(actor,base,True,True,0.,low,high,current,idle)
    self.assertIs(aa,low);self.assertIs(bb,high);np.testing.assert_array_equal(low,[294.,294.]);np.testing.assert_array_equal(high,[297.,297.]);self.assertTrue(actor._dayrx_failed)
if __name__=='__main__':unittest.main(verbosity=2)
