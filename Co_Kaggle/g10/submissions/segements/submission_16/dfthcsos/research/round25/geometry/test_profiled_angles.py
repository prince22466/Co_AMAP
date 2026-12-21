"""Finite-difference and periodicity checks for spectral variable projection."""
import unittest
import numpy as np
from quantized_pursuit import PairBasis
from profiled_angles import profile

class TestProjected(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(39)
        self.n,self.b,self.c=8,6,3
        self.pair=PairBasis(self.n)
        self.edges=np.array([[0,i] for i in range(1,self.n)])
        self.d=len(self.pair.i)
        x=self.rng.standard_normal((self.d,self.d))
        self.target=(x+x.T)/2.
        self.theta=self.rng.uniform(-1.,1.,size=(self.b,self.n-1))
        self.h=np.pi/32
        self.loc=np.ones_like(self.theta)

    def test_derivative_unpenalized_and_penalized(self):
        for weight in (0.,.30,1.3):
            f=lambda a:profile(a,self.target,self.pair,self.edges,self.c,weight,self.loc,self.h)
            v=self.rng.standard_normal(self.theta.shape);v/=np.linalg.norm(v)
            _,dv=f(self.theta);eps=5.e-7
            sec=(f(self.theta+eps*v)[0]-f(self.theta-eps*v)[0])/(2*eps)
            np.testing.assert_allclose(sec,np.sum(dv*v),rtol=2.e-7,atol=2.e-7)

    def test_exact_grid_has_no_regularization(self):
        stable=np.rint(self.theta/self.h)*self.h
        a,ya=profile(stable,self.target,self.pair,self.edges,self.c,0.,self.loc,self.h)
        b,yb=profile(stable,self.target,self.pair,self.edges,self.c,.30,self.loc,self.h)
        np.testing.assert_allclose([a],[b],rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(ya,yb,rtol=0.,atol=1.e-11)

if __name__=="__main__":
    unittest.main()
