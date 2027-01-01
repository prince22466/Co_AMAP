import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v10/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v10/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'exact_expected'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_MODE']='exact_expected'
 def test_exact_people_normalization(self):
  a=NS(ctx_now=True,ctx_empty=False,holiday_mode=False,ctx_eod_off=False,ctx_people=6.,total_zones=3,
       _v83_count_forecast=np.array([0.,2.,4.]))
  w=ns['_a4_score_weights'](a,slice(None),3,3)
  self.assertAlmostEqual(w.sum(),3.)
  self.assertGreater(w[0],0.);self.assertLess(w[0],w[1]);self.assertLess(w[1],w[2])
 def test_even_native_vacant_has_expected_risk(self):
  f=ns['_a4_weight_shortfall'];q=f(np.array([[0.,.5]]),np.array([[0.,.5]]),np.array([[298.,297.5]]),294.,297.,np.array([.1,1.]),np.array([[0.,1.]]))
  np.testing.assert_allclose(q,[[.1,.5]])
 def test_severe_vacancy_barrier(self):
  f=ns['_a4_weight_shortfall'];q=f(np.zeros((1,1)),np.zeros((1,1)),np.array([[303.]]),294.,297.,np.array([.01]),np.array([[0.]]))
  self.assertGreater(q[0,0],20.)
if __name__=='__main__':unittest.main()
