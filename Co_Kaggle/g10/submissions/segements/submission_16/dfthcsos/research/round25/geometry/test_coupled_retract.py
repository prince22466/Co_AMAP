"""Finite-difference and exact block/lattice checks on deterministic data."""
import unittest
import numpy as np
from quantized_pursuit import PairBasis, quantize
from coupled_retract import (retraction, group_obj, fit_local, x_from, lattice,
                             pairing, gram)

class TestRetraction(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.r,self.b,self.n,self.c=2,6,9,3
        self.pair=PairBasis(self.n)
        self.ori=self.rng.normal(size=(self.r,self.b,self.n))
        self.ori/=np.linalg.norm(self.ori,axis=-1,keepdims=True)
        self.w=self.rng.normal(size=(self.r,self.b,self.c))
        d=len(self.pair.i)
        x=self.rng.normal(size=(9,d))
        self.t=x.T@x
        self.edges=np.array([[0,i] for i in range(1,self.n)])

    def test_derivative_two_groups(self):
        z,f=retraction(self.ori,self.w,self.pair,self.t)
        v=self.rng.normal(size=len(z));v/=np.linalg.norm(v)
        val,g=f(z)
        du=(f(z+v*1.e-6)[0]-f(z-v*1.e-6)[0])/2.e-6
        np.testing.assert_allclose(du,g@v,rtol=5.e-7,atol=5.e-7)
        np.testing.assert_allclose(val,group_obj(x_from(self.ori,self.w,self.pair),self.t))

    def test_fitting_and_complete_lattice_decode(self):
        q,u=quantize(self.ori.reshape(-1,self.n),self.edges,6)
        q=q.reshape(self.r,self.b,-1); u=u.reshape(self.ori.shape)
        v,w,x=fit_local(u,self.w,self.t,self.pair)
        self.assertLessEqual(v,group_obj(x_from(u,self.w,self.pair),self.t)+1.e-9)
        fin,y,u1,w1,x1,trace=lattice(u,w,q,self.t,self.pair,self.edges,6,2)
        self.assertLessEqual(fin,v+1.e-9)
        q1,u2=quantize(u1.reshape(-1,self.n),self.edges,6)
        np.testing.assert_allclose(x1,x_from(u2.reshape(u1.shape),w1,self.pair),atol=2.e-12)
        np.testing.assert_allclose(fin,group_obj(x1,self.t),atol=1.e-10)

    def test_pairing_disjoint_groups(self):
        x=x_from(self.ori,self.w,self.pair)
        e=self.t-gram(x)
        p=pairing(x,e)
        self.assertEqual(p,[(0,1)])

if __name__=="__main__":
    unittest.main()
