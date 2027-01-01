import unittest,math
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
root=Path(__file__).parent
q=root/'source_v3/addon.py'
if not q.exists():q=root/'publish/source_v3/addon.py'
ns={'np':np,'math':math,'V82_COUNTER':Counter(),'A4_MODE':'soft_menu'}
exec(q.read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns)
class Tests(unittest.TestCase):
 def setUp(self):ns['V82_COUNTER'].clear();ns['A4_SOFT_OVERRIDE']=None;ns['A4_MODE']='soft_menu'
 def row(self,b0,b1):
    def f(*args,**kwargs):
        soft=ns['_a4_soft_enabled']()
        val=b1 if soft else b0
        if val is None:return None
        c=ns['V82_COUNTER'];c['v83_release_selected']+=1;c['v83_release_rooms']+=2;c['v83_release_proxy_saving']+=val
        return 'soft' if soft else 'native'
    ns['_a4_release_inner']=f
 def test_best(self):
    self.row(.1,.2)
    self.assertEqual(ns['_a4_release_menu'](SimpleNamespace()),'soft')
    self.assertEqual(ns['V82_COUNTER']['v83_release_selected'],1)
    self.assertAlmostEqual(ns['V82_COUNTER']['v83_release_proxy_saving'],.2)
    self.assertIsNone(ns['A4_SOFT_OVERRIDE'])
 def test_tie_native(self):
    self.row(.1,.1)
    self.assertEqual(ns['_a4_release_menu'](SimpleNamespace()),'native')
    self.assertEqual(ns['V82_COUNTER']['a4_menu_native_selected'],1)
 def test_unsupported(self):
    self.row(.1,None)
    self.assertEqual(ns['_a4_release_menu'](SimpleNamespace()),'native')
    self.row(None,None)
    self.assertIsNone(ns['_a4_release_menu'](SimpleNamespace()))
 def test_close_only(self):
    self.row(.1,.2);ns['A4_MODE']='soft_menu_close'
    self.assertEqual(ns['_a4_release_menu'](SimpleNamespace(_r3_phase='core')),'native')
    self.assertEqual(ns['_a4_release_menu'](SimpleNamespace(_r3_phase='close')),'soft')
if __name__=='__main__':unittest.main()
