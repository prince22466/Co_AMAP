import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).parent/'source_v16/addon.py'
if not p.exists():p=Path(__file__).parent/'publish/source_v16/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'ahu_coast_deadline'}
exec(p.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def test_supported_deadline(self):
  a=NS(total_zones=2,_v83_horizons=[1,3,6,12],_v83_pocc_future=np.array([[.02,.03],[.03,.04],[.15,.25],[.5,.5]]))
  self.assertEqual(ns['_a4_group_deadline'](a,slice(None)),4)
  a._v83_pocc_future[1]=[.2,.3]
  self.assertEqual(ns['_a4_group_deadline'](a,slice(None)),1)
 def test_unsupported(self):
  a=NS(total_zones=2)
  self.assertEqual(ns['_a4_group_deadline'](a,slice(None)),0)
if __name__=='__main__':unittest.main()
