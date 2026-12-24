import unittest,numpy as np
from hazard_features import HazardFeatures,FEATURES
class TestHazard(unittest.TestCase):
 def setUp(self):
  from pathlib import Path
  import sys
  # The exact feature schema is reproduced locally for this pure test.
  self.r=['innovation_centered_kW','innovation_kW','delta_measured_K','prediction_sigma_K','gain_K_per_kW','thermal_memory','current_pred_K','idle_pred_K','measured_K','observed_net_kW','pending_net_kW','previous1_damper_cmd','previous2_damper_cmd','previous1_valve_cmd','previous2_valve_cmd','previous1_ahu_run','previous1_water_run','outdoor_K']
  self.g=['headcount_gateway','inferred_room_cap','clock_hour','comfort_low_K','comfort_high_K','measured_tank_K','schedule_now','headcount_delta']
  self.X=np.ones((2,len(self.r)));self.G=np.array([1.,2.,17.,294.,297.,345.,1.,0.]);self.p=np.array([True,False]);self.c=np.array([2.,1.]);self.err=np.array([.01,np.nan])
  for k in ('current_pred_K','idle_pred_K','measured_K'):self.X[:,self.r.index(k)]=296.
 def test_prefix_and_reset(self):
  a=HazardFeatures(self.r,self.g);b=HazardFeatures(self.r,self.g)
  for t in range(5):
   x=self.X.copy();x[:,0]=t/10.;aa,_=a.one(x,self.G,self.p,self.c,self.err);bb,_=b.one(x,self.G,self.p,self.c,self.err)
   np.testing.assert_equal(aa,bb);self.assertEqual(aa.shape,(2,2*len(FEATURES)))
   if t==2:break
  a.one(self.X*2,self.G,self.p,self.c,self.err)
  aa,_=a.one(self.X,self.G,self.p,self.c,self.err,reset=True);bb,_=b.one(self.X,self.G,self.p,self.c,self.err,reset=True);np.testing.assert_equal(aa,bb)
 def test_latch_age_reversible(self):
  m=HazardFeatures(self.r,self.g);f,_=m.one(self.X,self.G,self.p,self.c,self.err);i=FEATURES.index('vacancy_latch_age_log')
  f2,_=m.one(self.X,self.G,self.p,self.c,self.err);self.assertGreater(f2[0,i],f[0,i])
  f3,_=m.one(self.X,self.G,np.array([False,True]),self.c,self.err);self.assertEqual(f3[0,i],0.)
if __name__=='__main__':unittest.main()
