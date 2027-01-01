import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v7/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v7/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'soft_menu_tail_nativecheck'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_WEIGHT_OVERRIDE']=None
 def fixture(self,score):
  u={};v=np.array([.5,.5]);z=np.zeros(2);one=np.ones(2);lo=np.full(2,294.);hi=np.full(2,297.)
  a=NS(slices={id(u):slice(None)},areas={id(u):v},horizon=3,ctx_now=True,ctx_soon=True,
    _step_weights=lambda *args:([.001]*3,[.001]*3,[True]*4,0.,0.,0.),
    _rollout_score=lambda *args:np.array(score))
  args=(u,300.,296.,hi-.1,hi+.1,one*.04,one*.15,lo,hi,294.,297.,-v,lo-hi,z.astype(bool),.03,
   np.array([True]),np.array([285.]),np.array([.7]),np.array([1.]),[v],v[None,:],z[None,:],['native'],np.array([1.]),0,False)
  ch=(True,285.,.7,1.,v*.8,v*.8,z,'soft')
  return a,args,ch
 def test_improvement(self):
  a,args,ch=self.fixture([.1,.09])
  self.assertAlmostEqual(ns['_a4_compare_rows'](a,args,None,ch,True),.01)
  self.assertIsNone(ns['A4_WEIGHT_OVERRIDE'])
 def test_reject(self):
  for v in ([.1,.12],[.1,np.inf],[.1,.1]):
   a,args,ch=self.fixture(v)
   self.assertIsNone(ns['_a4_compare_rows'](a,args,None,ch,True))
  self.assertIsNone(ns['A4_WEIGHT_OVERRIDE'])
 def test_forecast_safety(self):
  a,args,ch=self.fixture([.1,.09]);args=tuple(list(args[:-1])+[True])
  self.assertIsNone(ns['_a4_compare_rows'](a,args,None,ch,False))
if __name__=='__main__':unittest.main()
