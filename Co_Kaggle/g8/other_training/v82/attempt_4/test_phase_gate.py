import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v13/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v13/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'primary_no_decline'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_MODE']='primary_no_decline'
 def series(self,start,people,phase='core'):
  a=NS(_r3_phase=phase)
  for i,N in enumerate(people):
   a.ctx_hod=(start+i)/12
   ns['_a4_update_gate'](a,True,float(N))
  return a
 def test_rise_and_decline(self):
  a=self.series(72,[0,1,2,3,4,5]);self.assertTrue(ns['_a4_phase_gate'](a))
  self.assertTrue(a._a4_gate_rise)
  a=self.series(72,[7,6,6,5,4,4]);self.assertFalse(ns['_a4_phase_gate'](a))
 def test_close_plateau(self):
  a=self.series(200,[5,5,5,5,5,5],'close');self.assertFalse(ns['_a4_phase_gate'](a))
 def test_gap_resets(self):
  a=self.series(72,[0,1,2,3,4,5]);a.ctx_hod=10.
  ns['_a4_update_gate'](a,True,5.);self.assertFalse(ns['_a4_phase_gate'](a));self.assertEqual(len(a._a4_head_history),1)
 def test_rise_only(self):
  ns['A4_MODE']='primary_rise';a=self.series(72,[3,3,3,3,3,3])
  self.assertFalse(ns['_a4_phase_gate'](a))
if __name__=='__main__':unittest.main()
