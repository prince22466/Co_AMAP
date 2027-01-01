import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v6/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v6/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'soft_marginal'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear()
 def fixture(self):
  a=NS(response=NS(sigma=np.array([.01,.01])),horizon=3,ctx_now=True,ctx_soon=True,FAN_EFF=.7,AIR_RHO_CP=1.2,COOL_COP=3.,total_zones=2,
    _step_weights=lambda *args:([.001],None,None,None,None,None))
  return a,slice(None),np.array([.5,.5]),np.array([.2,.2]),np.array([297.2,297.2]),np.array([296.95,296.95]),np.array([.04,.04]),np.array([.15,.15]),np.array([297.22,297.22]),285.,285.,285.,.7,1.,296.95,300.,294.,297.,.03,1.6,285.
 def test_individual_selection(self):
  f=ns['_a4_marginal_ar'];args=self.fixture()
  out=f(*args,np.array([0.,.9]),np.array([0.,.8]),np.array([True,True]))
  self.assertLess(out[0],args[2][0]);self.assertGreaterEqual(out[1],out[0])
  self.assertTrue(np.all(out<=args[2]));self.assertTrue(np.all(out>=args[3]))
 def test_no_candidate_no_changes(self):
  f=ns['_a4_marginal_ar'];args=list(self.fixture());args[3]=args[2].copy()
  out=f(*args,np.array([0.,.9]),np.array([0.,.8]),np.array([False,False]))
  np.testing.assert_array_equal(out,args[2])
if __name__=='__main__':unittest.main()
