"""Small exact checks for single-edge suffix calculus and discrete search."""
import unittest
import numpy as np
from polish_e1 import rays, candidates_one, decode, row_polish
from pair_rows import gram_proposals

class ExactRows(unittest.TestCase):
    def setUp(self):
        self.edges=np.array([[0,6],[0,2],[6,4],[4,3],[2,5],[6,1],[5,7]])
        self.bits=7
        self.r=np.random.default_rng(108)

    def test_every_proposed_ray_matches_literal_decode(self):
        for _ in range(10):
            x=self.r.integers(1<<self.bits,size=len(self.edges))
            shifts=np.array([-5,-2,-1,1,2,5,64])
            u,B=candidates_one(x,self.edges,self.bits,shifts)
            np.testing.assert_allclose(u,decode(x[None],self.edges,self.bits)[0],atol=1.e-14)
            for k,d in enumerate(shifts):
                C=np.broadcast_to(x,(len(x),len(x))).copy()
                C.flat[::len(x)+1]+=d
                C %= 1<<self.bits
                np.testing.assert_allclose(B[k],decode(C,self.edges,self.bits),atol=1.e-14)

    def test_exact_improving_row_rayleigh(self):
        n=len(self.edges)+1
        for sign in (-1,1):
            x=self.r.integers(1<<self.bits,size=len(self.edges))
            f=self.r.normal(size=(n,n))
            q=sign*(f+f.T)
            before=decode(x[None],self.edges,self.bits)[0]
            w,tr=row_polish(x,q,self.edges,self.bits,np.array([-2,-1,1,2]),20,True)
            after=decode(w[None],self.edges,self.bits)[0]
            self.assertTrue(sum(tr)>0)
            self.assertTrue(after@q@after > before@q@before)

    def test_signed_cross_row_gram_matches_explicit_outer_products(self):
        novel=self.r.normal(size=(11,8))
        previous=self.r.normal(size=(11,8))
        sign=self.r.normal(size=11)
        new=(novel[:,:,None]*novel[:,None,:])
        old=(previous[:,:,None]*previous[:,None,:])
        delta=(sign[:,None,None]*(new-old)).reshape(11,-1)
        np.testing.assert_allclose(gram_proposals(novel,previous,sign),
                                   delta@delta.T,rtol=1.e-13,atol=2.e-13)


if __name__=="__main__":
    unittest.main()
