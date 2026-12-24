"""Test exact deployed target transformation without simulator/private labels."""
import ast,unittest
from pathlib import Path
import numpy as np
src=Path(__file__).with_name('controller_overlay.py').read_text();tree=ast.parse(src)
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='apply_occupancy_veto')
scope={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'exact deployed helper','exec'),scope)
veto=scope['apply_occupancy_veto']
class TestProjection(unittest.TestCase):
 def test_rejected_native_vacancy_restores_normal_band(self):
  lo=np.array([290.5,290.5,294.032]);hi=np.array([300.5,300.5,296.968])
  s=np.array([.021,.02,.04]);p=np.array([.2,.98,.08])
  a,b,n,ok,r=veto(lo,hi,(294.,297.),s,.018,.95,p,.9,True)
  np.testing.assert_equal(n,[True,True,False]);np.testing.assert_equal(ok,[False,True,False]);np.testing.assert_equal(r,[True,False,False])
  self.assertAlmostEqual(a[0],294.+.018+.95*.021);self.assertAlmostEqual(b[0],297.-.018-.95*.021)
  np.testing.assert_equal(a[1:],lo[1:]);np.testing.assert_equal(b[1:],hi[1:])
 def test_shadow_or_unsupported_does_not_change_any_target(self):
  lo=np.array([290.5,294.0]);hi=np.array([300.5,297.0])
  a,b,n,ok,r=veto(lo,hi,(294.,297.),np.array([.05,.05]),.018,.95,np.array([np.nan,.5]),.9,False)
  np.testing.assert_equal(a,lo);np.testing.assert_equal(b,hi);self.assertFalse(r.any())
if __name__=='__main__':unittest.main()
