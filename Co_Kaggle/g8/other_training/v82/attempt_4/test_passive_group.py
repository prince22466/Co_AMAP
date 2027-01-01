import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v14/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v14/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'ahu_coast_passive'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['_a4_compare_rows']=lambda *args,**kw:.01;ns['A4_MODE']='ahu_coast_passive'
 def fixture(self):
  u={};v=np.array([.5,.5]);z=np.zeros(2);one=np.ones(2);lo=np.full(2,294.);hi=np.full(2,297.);x=np.full(2,293.8)
  a=NS(ctx_now=True,ctx_empty=False,holiday_mode=False,ctx_eod_off=False,_v73_planner_blocked=False,_dayrx_failed=False,
       baseline=NS(_v73_complete_mapping=True),slices={id(u):slice(None)},total_zones=2,_v83_pocc=np.array([.03,.04]),
       response=NS(sigma=np.array([.01,.01])),MAX_FLOW_M3_S=2.,AIR_RHO_CP=1.2,AIR=1.,adaptive_hvac=False,_running_limits=lambda:None)
  args=(u,300.,296.,x,x+.12,one*.04,one*.15,lo,hi,294.,297.,-v,lo-hi,z.astype(bool),.03,
   np.array([True]),np.array([285.]),np.array([.7]),np.array([1.]),[v],v[None,:],z[None,:],['native'],np.array([1.]),0,False)
  return a,args
 def test_cold_warming_not_vetoed(self):
  a,args=self.fixture();row=ns['_a4_group_coast'](a,args,None)
  self.assertIsNotNone(row);self.assertEqual(ns['V82_COUNTER']['a4_group_cold_veto'],1)
 def test_passive_cold_worsening_veto(self):
  a,args=self.fixture();args=list(args);args[4]=np.array([293.6,293.6])
  self.assertIsNone(ns['_a4_group_coast'](a,tuple(args),None))
  self.assertEqual(ns['V82_COUNTER']['a4_group_coast_veto'],1)
if __name__=='__main__':unittest.main()
