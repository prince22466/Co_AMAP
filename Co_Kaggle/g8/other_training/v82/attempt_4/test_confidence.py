import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v17/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v17/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'soft_menu_confidence'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def fixture(self):
  u={};v=np.array([.5,.5]);z=np.zeros(2);one=np.ones(2);lo=np.full(2,294.);hi=np.full(2,297.);x=np.full(2,297.)
  a=NS(slices={id(u):slice(None)},total_zones=2,_v83_pocc=np.array([.1,.2]),_v83_count_forecast=np.array([.15,.25]),
    response=NS(sigma=np.array([.02,.02])),horizon=3,ctx_now=True,ctx_soon=True,COOL_COP=3.,_step_weights=lambda *args:([.001],None,None,None,None,None))
  args=(u,300.,296.,x,x+.1,one*.04,one*.15,lo,hi,294.,297.,-v,lo-hi,z.astype(bool),.03,
   np.array([True]),np.array([285.]),np.array([.7]),np.array([1.]),[v],v[None,:],z[None,:],['native'],np.array([1.]),0,False)
  return a,args,(True,285.,.7,1.,v*.5,v*.5,z,'soft')
 def test_uncertainty_budget(self):
  a,args,q=self.fixture();f=ns['_a4_confidence_budget']
  self.assertEqual(f(a,args,q,q),0.)
  c=f(a,args,None,q);self.assertGreater(c,0.)
  a.response.sigma[:]=.05
  self.assertGreater(f(a,args,None,q),c)
 def test_invalid_fallback(self):
  a,args,q=self.fixture();a._v83_count_forecast[:]=0.
  self.assertEqual(ns['_a4_confidence_budget'](a,args,None,q),math.inf)
if __name__=='__main__':unittest.main()
