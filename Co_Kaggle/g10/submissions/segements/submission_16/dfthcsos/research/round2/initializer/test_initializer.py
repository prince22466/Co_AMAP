"""Small algebraic fixtures independent of the full FeMoCo evaluation."""
import unittest
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from df_positive_control import encode,tree
from group_init import pairs,pack,unpack,fit_group,pivoted_target

class InitTest(unittest.TestCase):
 def test_packed_isometry(self):
  n=5; rng=np.random.default_rng(42)
  x=rng.normal(size=(4,n,n));x=(x+x.swapaxes(1,2))/2
  a=pack(x,pairs(n));self.assertTrue(np.allclose(unpack(a,n,pairs(n)),x))
  self.assertAlmostEqual(np.linalg.norm(a),np.linalg.norm(x),places=13)
 def test_orthogonal_gauge(self):
  rng=np.random.default_rng(17);a=rng.normal(size=(9,14));q,_=np.linalg.qr(rng.normal(size=(9,9)))
  self.assertTrue(np.allclose((q@a).T@(q@a),a.T@a,atol=1e-12))
 def test_exact_diagonal_modes(self):
  modes=np.array([np.diag([1.,-.2,.3]),np.diag([.8,.7,-.5])]); idx=pairs(3); target=pack(modes,idx)
  _,_,before,after,_=fit_group(np.eye(3),target,0,idx)
  self.assertTrue(np.allclose(before,target,atol=1e-8));self.assertTrue(np.allclose(after,target,atol=1e-8))
 def test_pivoted_full_rank(self):
  rng=np.random.default_rng(31);dyn=rng.normal(size=(6,6));q,_=np.linalg.qr(dyn);d=np.arange(1.,7.)
  f=pivoted_target(d,q,6)
  self.assertTrue(np.allclose(f.T@f,(q*d)@q.T,atol=1e-12))
 def test_tree_roundtrip(self):
  rng=np.random.default_rng(17);x=rng.normal(size=(5,76));x/=np.linalg.norm(x,axis=1,keepdims=True)
  e=tree(76);b=16;w=encode(x,e,b);rec=reconstruct_u_vectors(w/(1<<(b-1)),e)
  self.assertLess(float(np.max(np.linalg.norm(rec-x,axis=1))),.001)

if __name__=="__main__":unittest.main()
