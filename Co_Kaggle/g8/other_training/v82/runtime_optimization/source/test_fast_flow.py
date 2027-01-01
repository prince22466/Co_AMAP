import importlib.util,unittest, numpy as np
from pathlib import Path
from unittest.mock import patch
from fast_flow import fast_solve,topology
file=Path(__file__).parent.parent/'long_research/promotion_v82/_g8v81_adaptive_flow_occupancy.py'
spec=importlib.util.spec_from_file_location('original_flow',file);orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
class TestFlow(unittest.TestCase):
 def case(self,n,K,C,state,seed):
  rng=np.random.default_rng(seed);f=orig.FlowOccupancy(n,state_weight=.15 if state else 0.,margin_enabled=True)
  f.N=rng.integers(1,n*2+1,K).tolist();f.P=[rng.dirichlet(np.ones(5),size=n) for _ in range(K)];f.Pstate=[rng.normal(size=n) for _ in range(K)];f.state_count=rng.integers(1,20,K).tolist()
  return f
 def test_exact_lp(self):
  from types import SimpleNamespace
  for n,K,C,state in [(3,1,2,True),(30,17,3,True),(85,31,2,False),(12,4,8,True)]:
   f=self.case(n,K,C,state,5);calls=[]
   def capture(c,**kwargs):
    calls.append((c,kwargs));return SimpleNamespace(success=False)
   with patch.object(orig,'linprog',capture):self.assertIsNone(f._solve(C,2.,.15,True))
   with patch('fast_flow.linprog',capture):self.assertIsNone(fast_solve(f,C,2.,.15,True))
   (a,x),(b,y)=calls
   np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(x['b_eq'],y['b_eq']);np.testing.assert_array_equal(x['bounds'],y['bounds'])
   for k in ('indices','indptr','data'):np.testing.assert_array_equal(getattr(x['A_eq'],k),getattr(y['A_eq'],k))
 def test_actual_solve(self):
  for i in range(10):
   f=self.case(12,5+i,2,True,i);a=f._solve(2,2.,.15,True);m=f.margin.copy();b=fast_solve(f,2,2.,.15,True)
   np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(m,f.margin)
 def test_cache_bounded(self):
  for k in range(1,9):topology(12,k,2,True)
  self.assertLessEqual(topology.cache_info().currsize,3)
if __name__=='__main__':unittest.main()
