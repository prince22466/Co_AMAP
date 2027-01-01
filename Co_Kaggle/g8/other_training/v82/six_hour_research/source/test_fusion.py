import unittest,numpy as np
from fusion_policy import adaptive_fusion
class FusionTests(unittest.TestCase):
 def sample(self):
  v=(None,None,None,np.array([0.,2.,3.]),np.array([.01,.8,.99]),None,None,np.array([[.3,.8,.99]]))
  h=(None,None,None,np.array([1.,.5,2.]),np.array([.85,.3,.85]),None,None,np.array([[.8,.4,.9]]))
  return v,h
 def test_conservation(self):
  v,h=self.sample()
  for mode in ('confidence','disagreement','depart','vacancy'):
   mu,p,q=adaptive_fusion(v,h,.9,[15.,5.,1.],[0,2,3],dict(mode=mode),'close',-.4)
   self.assertAlmostEqual(mu.sum(),(.9*v[3]+.1*h[3]).sum());self.assertTrue(np.all(p<=mu));self.assertTrue(np.all(q>=p))
 def test_projection_guard_preserves_neutral_room(self):
  v=(None,None,None,np.array([5.,.0255]),np.array([.9,.0255]),None,None,np.array([[.9,.0255]]))
  h=(None,None,None,np.array([1.,.0255]),np.array([.4,.0255]),None,None,np.array([[.4,.0255]]))
  cfg=dict(mode='confidence',amplitude=.35)
  m0,p0,_=adaptive_fusion(v,h,.9,[15.,np.nan],[5.,0.],cfg,'close')
  self.assertLess(p0[1],.025)
  m,p,q=adaptive_fusion(v,h,.9,[15.,np.nan],[5.,0.],dict(cfg,projection_guard=True),'close')
  self.assertAlmostEqual(p[1],.0255);self.assertAlmostEqual(m.sum(),m0.sum());self.assertTrue(np.all(p<=m+1.e-10));self.assertTrue(np.all(q>=p))
 def test_missing(self):
  v,h=self.sample();self.assertIsNone(adaptive_fusion(v,h,.9,None,None,{},'core'))
 def test_invalid_fallback(self):
  v,h=self.sample();v=list(v);v[4][1]=np.nan
  self.assertIsNone(adaptive_fusion(v,h,.9,[15,5,1],[0,2,3],{},'close'))
if __name__=='__main__':unittest.main()
