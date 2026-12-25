import unittest,numpy as np
from factorized import probabilities,factor_loss,arrival_cdf,vacancy_streak
class FactorTests(unittest.TestCase):
    def test_alignment(self):
        y=np.zeros((1,36),np.float32);y[0,12]=-20;y[0,13]=30;v,s,g,h=probabilities(y,np.zeros((1,12),np.float32));self.assertLess(g[0,9],1e-6);self.assertGreater(g[0,10],.999999);self.assertAlmostEqual(g[0,11],1.)
    def test_aux_label(self):
        a=np.array([[0,1],[0,0],[2,0],[0,0]]);np.testing.assert_equal(vacancy_streak(a),[[1,0],[2,1],[0,2],[1,3]])
    def test_gradient(self):
        rng=np.random.default_rng(42);y=rng.normal(size=(4,36)).astype(np.float64);offset=np.full((4,12),-2.);target=np.zeros_like(y);target[0,3]=1;risk=np.ones((4,12),bool);risk[0,4:]=False;st=np.array([9,3,7,0]);l,g=factor_loss(y,offset,target,risk,st)
        for idx in [(0,3),(1,8),(2,0),(0,14),(1,15),(3,23)]:
            v=y[idx];d=1e-5;y[idx]=v+d;a=factor_loss(y,offset,target,risk,st)[0];y[idx]=v-d;b=factor_loss(y,offset,target,risk,st)[0];y[idx]=v;self.assertAlmostEqual(g[idx],(a-b)/(2*d),delta=1e-5)
    def test_cdf_monotonic(self):
        a=arrival_cdf(np.random.default_rng(3).normal(size=(5,36)),np.zeros((5,12)));self.assertTrue(np.all(np.diff(a,axis=1)>=0))
if __name__=='__main__':unittest.main()
