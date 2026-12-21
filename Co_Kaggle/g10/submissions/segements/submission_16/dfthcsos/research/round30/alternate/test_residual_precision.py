"""Finite-difference and deterministic cohort offer checks."""
import unittest
import numpy as np
from quantized_pursuit import PairBasis,fit_block
from asym_precision import decode
from residual_precision import derivative,offer_columns

class PhysicalKnownAnswer(unittest.TestCase):
    def test_group_angle_envelope_matches_centered_difference(self):
        pair=PairBasis(4)
        rng=np.random.default_rng(180)
        e=np.array([[0,1],[0,2],[1,3]],dtype=int)
        a=rng.integers(0,32,(5,3),dtype=np.int64)
        u=decode(a,e,5)
        U=rng.normal(size=(4,10))
        M=U.T@U-.31*np.eye(10)
        value,w,x=fit_block(M,pair.feature(u),3)
        g=derivative(w,x,u,M,pair,a,e)
        d=rng.standard_normal(a.shape)
        def loss(h):
            v=decode(a+h*d,e,5)
            val,_,_=fit_block(M,pair.feature(v),3)
            return -val
        eps=1.e-5
        np.testing.assert_allclose(float(np.vdot(g,d)),(loss(eps)-loss(-eps))/(2*eps),rtol=3.e-6,atol=2.e-8)
    def test_cohort_changes_only_selected_columns(self):
        rng=np.random.default_rng(611)
        t=rng.integers(0,32,(31,75),dtype=np.int64)
        g=rng.normal(size=t.shape)
        offers=offer_columns(t,g,0)
        self.assertTrue(len(offers)>15)
        for merit,o,c,d,k in offers:
            self.assertTrue(merit>0)
            np.testing.assert_array_equal(np.flatnonzero(np.any(t!=o,axis=0)),np.sort(c))
            self.assertGreaterEqual(o.min(),0)
            self.assertLess(o.max(),32)

if __name__=='__main__':unittest.main()
