import importlib.util,unittest,time,numpy as np
from pathlib import Path
from fast_cond import fast_cond
file=Path(__file__).parent.parent/'long_research/promotion_v82/_g8v81_adaptive_pulse_filter.py'
spec=importlib.util.spec_from_file_location('original_pulse',file);orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
class TestCond(unittest.TestCase):
 def test_equal_distribution(self):
  rng=np.random.default_rng(42);maxerr=0.
  for n in (1,3,30,85):
   f=orig.PulseFilter(n)
   for k in (7,13):
    for N in (0,1,n,n*(k-1)//2,n*(k-1)):
     for structured in (False,True):
      p=rng.random((n,k))
      if structured:p[p<.6]=0.
      a=f.cond(p,N);b=fast_cond(f,p,N)
      self.assertEqual(a is None,b is None)
      if a is not None:
       np.testing.assert_allclose(a,b,rtol=3e-13,atol=2e-15);maxerr=max(maxerr,np.max(abs(a-b)))
  print('maximum coefficient error',maxerr)
 def test_timing(self):
  rng=np.random.default_rng(1)
  for n in (30,85):
   p=rng.random((n,13));f=orig.PulseFilter(n);N=n*6
   t=time.perf_counter()
   for _ in range(25):f.cond(p,N)
   old=time.perf_counter()-t;t=time.perf_counter()
   for _ in range(25):fast_cond(f,p,N)
   new=time.perf_counter()-t;print(n,old*40,new*40,old/new)
if __name__=='__main__':unittest.main()
