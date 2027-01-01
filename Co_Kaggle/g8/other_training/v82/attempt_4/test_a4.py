import unittest, math
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parent
q=root/'source_v2'/'addon.py'
if not q.exists():q=root/'addon.py'
with open(q) as f:
    s=f.read().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0]
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'soft'}
exec(s,ns)
class A4Tests(unittest.TestCase):
 def setUp(self):
    ns['A4_MODE']='soft'; ns['V82_COUNTER'].clear()
 def test_monotonic(self):
    a=NS(total_zones=5)
    p=np.linspace(0,1,5)
    w=ns['_a4_allowance'](a,slice(None),p,np.ones(5,bool))
    self.assertTrue(np.all(np.diff(w)<=0));self.assertEqual(w[-1],0.)
    self.assertEqual(w[0],1.)
 def test_future_veto_smooth(self):
    a=NS(total_zones=2,_v83_pocc_future=np.array([[.9,.2]]),_v83_horizons=[2])
    w=ns['_a4_allowance'](a,slice(None),np.array([.1,.1]),np.ones(2,bool))
    self.assertLess(w[0],w[1])
 def test_support(self):
    a=NS(total_zones=2)
    w=ns['_a4_allowance'](a,slice(None),np.array([.3,.3]),np.array([False,True]))
    self.assertLess(w[0],w[1])
 def test_guard_invalid(self):
    w=ns['_a4_allowance'](NS(total_zones=1),slice(None),[np.nan],np.array([True]))
    self.assertEqual(w[0],0.)
 def test_weight_score(self):
    ns['A4_MODE']='weighted'
    a=NS(ctx_now=True,ctx_empty=False,holiday_mode=False,ctx_eod_off=False,ctx_people=3,total_zones=3,_v83_count_forecast=np.array([0.,1.,2.]))
    w=ns['_a4_score_weights'](a,slice(None),2,3)
    self.assertTrue(np.all(np.diff(w)>0))
    self.assertEqual(ns['_a4_score_weights'](a,slice(None),2,3).shape,(3,))
    a.ctx_people=0;self.assertIsNone(ns['_a4_score_weights'](a,slice(None),2,3))
 def test_large_dev_unmodified_slope(self):
    f=ns['_a4_weight_shortfall'];dev=np.array([[5.,6.]])
    y=f(dev,dev,np.array([[302.,303.]]),294.,297.,np.array([.5,.5]),None)
    np.testing.assert_allclose(y,[ [4.75,5.75] ])
 def fixture(self):
    u={'zones':[1,2]}
    a=NS(_v73_planner_blocked=False,_dayrx_failed=False,holiday_mode=False,ctx_hod=10.,arrived=True,
         response=NS(gain=np.array([.08,.08]),memory=np.array([.2,.2]),sigma=np.array([.012,.012])),
         _running_limits=lambda:None,slices={id(u):slice(None)},MAX_FLOW_M3_S=2.,AIR_RHO_CP=1.2,AIR=1.,
         adaptive_hvac=False,ctx_outdoor=[300.],areas={id(u):np.array([.5,.5])})
    b=NS(_v73_complete_mapping=True,morning=6.,comfort=(294.,297.),ahus=[u])
    return a,b,np.array([294.1,294.1]),np.array([296.9,296.9]),np.array([296.4,296.4]),np.array([296.5,296.5])
 def test_fast_setback(self):
    ns['A4_MODE']='fast'
    a,b,L,U,t,i=self.fixture()
    lo,hi,r=ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)
    self.assertEqual(r,'qualified');self.assertTrue(np.all(hi>U));self.assertTrue(np.all(lo<L))
 def test_fast_opening_hold(self):
    ns['A4_MODE']='fast'
    a,b,L,U,t,i=self.fixture();a.arrived=False;a.ctx_hod=6.
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)[2],'opening_hold')
 def test_bands_continuous(self):
    ns['A4_MODE']='bands'
    a,b,L,U,t,i=self.fixture()
    a.ctx_empty=a.ctx_eod_off=False;a.total_zones=2
    a._v83_pocc=np.array([.0,1.]);a._emergency_risk=lambda *args:(False,False)
    l,u=ns['_a4_soft_bands'](a,b,True,2.,L,U,t,i)
    self.assertGreater(u[0],U[0]);self.assertEqual(u[1],U[1])
    self.assertLessEqual(u[0],297.45);self.assertEqual(l[1],L[1])
    a._v83_pocc=np.array([.5,1.])
    _,u2=ns['_a4_soft_bands'](a,b,True,2.,L,U,t,i)
    self.assertGreater(u2[0],U[0]);self.assertLess(u2[0],u[0])
 def test_bands_native_vacant_softening(self):
    ns['A4_MODE']='bands_vacant'
    a,b,L,U,t,i=self.fixture()
    a.ctx_empty=a.ctx_eod_off=False;a.total_zones=2
    a._v83_pocc=np.array([.5,0.]);a._emergency_risk=lambda *args:(False,False)
    L[0]=290.;U[0]=301.
    l,u=ns['_a4_soft_bands'](a,b,True,2.,L,U,t,i)
    self.assertEqual(l[0],293.);self.assertEqual(u[0],298.)
    self.assertEqual(l[1],L[1]);self.assertEqual(u[1],U[1])
 def test_cold_reheat_guard(self):
    ns['A4_MODE']='fast'
    a,b,L,U,t,i=self.fixture()
    t[:]=294.15;i[:]=293.97
    a.ctx_outdoor=[274.]
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)[2],'heat_recovery')
    a.ctx_tank=350.;a.WATER=.20;a.DISCHARGE=308.15
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)[2],'qualified')
 def test_immediate_still_fenced(self):
    ns['A4_MODE']='fast_immediate'
    a,b,L,U,t,i=self.fixture();a.arrived=False;a.ctx_hod=6.
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)[2],'qualified')
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i+1.)[2],'coast_fence')
 def test_fast_missing_positive_and_risk(self):
    ns['A4_MODE']='fast';a,b,L,U,t,i=self.fixture()
    for n in (1.,np.nan):self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,n,L,U,t,i)[2],'not_zero')
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i+1.)[2],'coast_fence')
    a._v73_planner_blocked=True
    self.assertEqual(ns['_a4_fast_targets'](a,b,True,True,0.,L,U,t,i)[2],'native_guard')
if __name__=='__main__':unittest.main()
