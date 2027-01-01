import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v5/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v5/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'primary_future'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_MODE']='primary_future'
 def actor(self):
  return NS(ctx_now=True,ctx_empty=False,holiday_mode=False,ctx_eod_off=False,ctx_people=2.,total_zones=2,horizon=4,
   _v83_count_forecast=np.array([2.,0.]),_v83_count_future=np.array([[0.,2.]]),_v83_pocc_future=np.array([[0.,1.]]),_v83_horizons=[4])
 def test_later_counts(self):
  w=ns['_a4_score_weights'](self.actor(),slice(None),2,2)
  self.assertEqual(w.shape,(4,2));self.assertGreater(w[0,0],w[0,1]);self.assertGreater(w[3,1],w[3,0])
  self.assertEqual(ns['V82_COUNTER']['a4_future_weight_rollouts'],1)
 def test_missing_future_native(self):
  a=self.actor();a._v83_horizons=[]
  w=ns['_a4_score_weights'](a,slice(None),2,2)
  self.assertEqual(w.shape,(2,))
 def test_terminal_vacancy(self):
  ns['A4_MODE']='primary_terminal'
  w=ns['_a4_terminal_weights'](self.actor(),slice(None),2,np.array([[1.,0.]]))
  np.testing.assert_allclose(w,[.65,.35])
  a=self.actor();a._v83_horizons=[];a._v83_pocc_future=np.empty((0,2))
  self.assertIsNone(ns['_a4_terminal_weights'](a,slice(None),2,np.array([[1.,0.]])))
 def test_multistrength_selects_middle(self):
  ns['A4_MODE']='soft_menu_multi'
  def fn(*args,**kwargs):
   soft=ns['_a4_soft_enabled']();strength=ns['A4_SOFT_STRENGTH']
   val=.1 if not soft else .3 if strength==.60 else .2
   c=ns['V82_COUNTER'];c['v83_release_selected']+=1;c['v83_release_rooms']+=1;c['v83_release_proxy_saving']+=val
   return strength if soft else 0
  ns['_a4_release_inner']=fn
  self.assertEqual(ns['_a4_release_menu'](NS()),.60)
  self.assertEqual(ns['V82_COUNTER']['v83_release_selected'],1)
  self.assertEqual(ns['A4_SOFT_STRENGTH'],1.)
  self.assertIsNone(ns['A4_SOFT_OVERRIDE'])
 def test_tail_certainty_and_monotonicity(self):
  ns['A4_MODE']='soft_menu_multi_tail'
  p=np.linspace(0,1,6)
  a=NS(total_zones=6)
  v=ns['_a4_allowance'](a,slice(None),p,np.ones(6,bool))
  self.assertTrue(np.all(np.diff(v)<=0));self.assertEqual(v[-1],0.)
  self.assertLess(v[1],.2)
if __name__=='__main__':unittest.main()
