import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v11/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v11/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'ahu_coast_bounded'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def actor(self):
  u={};v=np.array([.5,.5]);z=np.zeros(2);one=np.ones(2);lo=np.full(2,294.);hi=np.full(2,297.);x=np.full(2,296.5)
  a=NS(ctx_now=True,ctx_soon=True,ctx_empty=False,holiday_mode=False,ctx_eod_off=False,slices={id(u):slice(None)},areas={id(u):v},total_zones=2,
       _v83_pocc=np.array([.01,.01]),_v83_count_forecast=np.array([.01,.01]),response=NS(sigma=np.array([.01,.01])),
       MAX_FLOW_M3_S=2.,AIR_RHO_CP=1.2,AIR=1.,FAN_EFF=.7,COOL_COP=3.,adaptive_hvac=False,_running_limits=lambda:None,horizon=4,
       _step_weights=lambda h,*args:([.001]*h,[0.]*h,[True]*(h+1),0.,0.,1.))
  args=(u,300.,296.,x,x+.01,one*.04,one*.15,lo,hi,294.,297.,-v,lo-hi,z.astype(bool),.03,
   np.array([True]),np.array([285.]),np.array([.7]),np.array([1.]),[v],v[None,:],z[None,:],['native'],np.array([1.]),0,False)
  return a,args,(False,305.,.7,1.,z,z,z,'off')
 def test_coast_gain(self):
  a,args,row=self.actor();g=ns['_a4_group_proxy'](a,args,None,row)
  self.assertIsNotNone(g);self.assertGreater(g,0.)
 def test_fence(self):
  a,args,row=self.actor();args=list(args);args[4]=np.array([298.,298.])
  self.assertIsNone(ns['_a4_group_proxy'](a,tuple(args),None,row))
if __name__=='__main__':unittest.main()
