"""Fault-injection tests through the actual packaged policy, no simulator rollout."""
import sys,unittest,importlib,numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scipy.sparse import csr_matrix
R=Path(__file__).parent.resolve()
sys.path.insert(0,str(R.parent.parent/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller
def get(path):
 return load_controller(81,path=path).get_action.__globals__
class TestRuntimeGuards(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.old=get(R.parent/'final_network.ipynb');cls.new=get(R/'runtime_guard_candidate.ipynb')
 def simple(self,g,answer,upper=(1.,),bal=(1.,-1.),cost=(0.,)):
  k=len(upper);A=csr_matrix(np.vstack((np.ones(k),-np.ones(k))))
  s=SimpleNamespace(n=45,N=list(range(12)))
  with patch.dict(g,{'network_ssap':lambda *args:answer}):
   return g['_v82_try_network'](s,np.array(cost),A,np.array(bal),None,np.zeros(k,int),np.ones(k,int),np.array(upper),2)
 def test_invalid_certificates(self):
  nan_answer=(True,np.array([1.]),np.array([np.nan,np.nan]),1)
  self.assertIsNotNone(self.simple(self.old,nan_answer))
  for answer in (nan_answer,(True,np.array([1.]),np.array([np.inf,0.]),1),(True,np.array([1.]),np.array([0.]),1),(True,np.array([np.nan]),np.zeros(2),1)):
   self.assertIsNone(self.simple(self.new,answer))
  fractional=(True,np.array([.5,.5]),np.zeros(2),1)
  self.assertIsNone(self.simple(self.new,fractional,(1.,1.),cost=(0.,0.)))
 def test_valid_certificate_unchanged(self):
  answer=(True,np.array([1.]),np.zeros(2),1)
  a,b=self.simple(self.old,answer),self.simple(self.new,answer)
  self.assertIsNotNone(a);self.assertIsNotNone(b)
  np.testing.assert_array_equal(a.x,b.x);np.testing.assert_array_equal(a.eqlin.marginals,b.eqlin.marginals)
 def case(self,g,invalid=False):
  f=g['_v82_flow'](45,state_weight=.15,margin_enabled=True)
  rng=np.random.default_rng(42);f.N=list(range(1,13));f.P=[rng.dirichlet(np.ones(5),size=45) for _ in f.N];f.Pstate=[rng.normal(size=45) for _ in f.N];f.state_count=[1]*len(f.N)
  if invalid:f.Pstate[0][0]=np.nan
  return f
 def test_actual_network_and_valid_outputs(self):
  a,b=self.case(self.old),self.case(self.new)
  x=a._solve(2,2.,.15,True);y=b._solve(2,2.,.15,True)
  self.assertIsNotNone(x);self.assertIsNotNone(y);self.assertEqual(a._v82_last_solver,'network');self.assertEqual(b._v82_last_solver,'network')
  np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(a.margin,b.margin)
 def test_invalid_cost_abstains(self):
  with patch.dict(self.new,{'linprog':lambda *a,**kw: self.fail('invalid objective reached LP solver'),'network_ssap':lambda *a:self.fail('invalid objective reached network solver')}):
   self.assertIsNone(self.case(self.new,True)._solve(2,2.,.15,True))
 def test_no_numba_and_threadpool_failure(self):
  import threadpoolctl
  with patch.dict(sys.modules,{'numba':None}),patch.object(threadpoolctl,'threadpool_limits',side_effect=RuntimeError('injected backend failure')):
   g=get(R/'runtime_guard_candidate.ipynb')
  self.assertIsNone(g['network_ssap']);self.assertIsNone(g['_v82_tree_jit'])
  f=self.case(g)
  y=f._solve(2,2.,.15,True)
  self.assertIsNotNone(y);self.assertEqual(f._v82_last_solver,'highs')
  # Frozen heat inference remains available after the optional JIT fails.
  m=g['_v81_heat_model']['clf'];X=np.zeros((2,m.n_features_in_));raw=m._raw(X)
  self.assertTrue(np.isfinite(raw).all())
if __name__=='__main__':unittest.main()
