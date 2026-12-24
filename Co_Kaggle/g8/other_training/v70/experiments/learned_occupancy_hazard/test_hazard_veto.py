import ast,unittest
from pathlib import Path
import numpy as np
tree=ast.parse(Path(__file__).with_name('hazard_overlay.py').read_text())
f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='hazard_veto_projection')
scope={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'exact hazard projection','exec'),scope)
veto=scope['hazard_veto_projection']
class TestProjection(unittest.TestCase):
 def test_high_hazard_restores_occupied_band(self):
  lo=np.array([290.5,290.5,294.02]);hi=np.array([300.5,300.5,296.98])
  a,b,ok,retract=veto(lo,hi,(294.,297.),np.array([.02,.04,.05]),.018,.95,np.array([True,True,False]),np.array([2.,-3.,3.]),0.,True)
  np.testing.assert_equal(ok,[False,True,False]);np.testing.assert_equal(retract,[True,False,False])
  self.assertAlmostEqual(a[0],294+.018+.95*.02);self.assertAlmostEqual(b[0],297-.018-.95*.02)
  np.testing.assert_equal(a[1:],lo[1:]);np.testing.assert_equal(b[1:],hi[1:])
 def test_unsupported_and_shadow_fail_closed(self):
  lo=np.array([290.5]);hi=np.array([300.5]);p=np.array([True])
  for score,enabled in [(np.array([np.nan]),True),(np.array([1.]),False)]:
   a,b,_,r=veto(lo,hi,(294.,297.),np.array([.02]),.018,.95,p,score,0.,enabled)
   np.testing.assert_equal(a,lo);np.testing.assert_equal(b,hi);self.assertFalse(r.any())
if __name__=='__main__':unittest.main()
