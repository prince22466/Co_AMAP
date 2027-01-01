import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v12/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v12/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'ahu_coast_adaptive'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def test_slack_bounds_support(self):
  u={};v=np.array([.5,.5]);z=np.zeros(2);one=np.ones(2);lo=np.full(2,294.);hi=np.full(2,297.);x=np.full(2,296.5)
  a=NS(slices={id(u):slice(None)},_v83_pocc=np.array([0.,1.]),response=NS(sigma=np.array([.02,.02])),
       MAX_FLOW_M3_S=2.,AIR_RHO_CP=1.2,AIR=1.,adaptive_hvac=False,_running_limits=lambda:None)
  args=(u,300.,296.,x,x+.01,one*.04,one*.15,lo,hi,294.,297.,-v,lo-hi,z.astype(bool),.03,
   np.array([True]),np.array([285.]),np.array([.7]),np.array([1.]),[v],v[None,:],z[None,:],['native'],np.array([1.]),0,False)
  s,ar,S=ns['_a4_group_slack'](a,args)
  self.assertGreater(s[0],0.);self.assertEqual(s[1],0.);self.assertLessEqual(s[0],.8)
  a.response.sigma[:]=.25
  t,*_=ns['_a4_group_slack'](a,args)
  self.assertLessEqual(t[0],s[0])
if __name__=='__main__':unittest.main()
