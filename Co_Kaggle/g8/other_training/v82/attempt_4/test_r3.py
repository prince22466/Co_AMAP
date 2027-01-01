import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v8/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v8/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'r3_room_checked','V83_CONFIG':{'release':True}}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['V83_CONFIG']={'release':True};ns['_R3_RELEASE']=lambda *args,**kw:'native'
 def test_restore_and_accept(self):
  q=(True,285.,.7,1.,np.zeros(1),np.zeros(1),np.zeros(1),'r3')
  def f(*args,**kw):
   self.assertTrue(ns['V83_CONFIG']['opt']);self.assertEqual(ns['V83_CONFIG']['family'],'room');return q
  ns['_A4_R3_OPT']=f;ns['_a4_compare_rows']=lambda *args,**kw:.01
  self.assertIs(ns['_a4_r3_candidate'](NS()),q)
  self.assertEqual(ns['V83_CONFIG'],{'release':True})
 def test_reheat_and_reject(self):
  ns['_A4_R3_OPT']=lambda *args,**kw:(True,285.,.7,1.,np.zeros(1),np.zeros(1),np.array([.01]),'r3')
  self.assertEqual(ns['_a4_r3_candidate'](NS()),'native')
  self.assertEqual(ns['V82_COUNTER']['a4_r3_reheat_veto'],1)
  ns['_A4_R3_OPT']=lambda *args,**kw:None
  self.assertEqual(ns['_a4_r3_candidate'](NS()),'native')
  self.assertEqual(ns['V83_CONFIG'],{'release':True})
if __name__=='__main__':unittest.main()
