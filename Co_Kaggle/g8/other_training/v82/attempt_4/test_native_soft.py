import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v15/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v15/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'native_soft_close'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_MODE']='native_soft_close';ns['A4_SOFT_OVERRIDE']=None
 def test_native_close_only(self):
  ns['_a4_release_inner']=lambda *args,**kw:ns['_a4_soft_enabled']()
  self.assertFalse(ns['_a4_release_menu'](NS(_r3_phase='core')))
  self.assertIsNone(ns['A4_SOFT_OVERRIDE'])
  self.assertTrue(ns['_a4_release_menu'](NS(_r3_phase='close')))
 def test_native_soft_bounded(self):
  ns['A4_MODE']='native_soft_tail'
  p=np.linspace(0,1,6)
  x=ns['_a4_allowance'](NS(total_zones=6),slice(None),p,np.ones(6,bool))
  self.assertTrue(np.all((x>=0.)&(x<=1.)))
  self.assertTrue(np.all(np.diff(x)<=0.));self.assertEqual(x[-1],0.)
if __name__=='__main__':unittest.main()
