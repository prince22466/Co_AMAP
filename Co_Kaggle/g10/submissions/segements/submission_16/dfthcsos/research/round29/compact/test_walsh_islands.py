"""Known-answer controls for compact FeMoCo hierarchical physical rays."""
import unittest
import numpy as np
from quantized_pursuit import PairBasis,quantize
from walsh_islands import IslandBank,tree_order,recalc

class WalshIslands(unittest.TestCase):
    def test_internal_program_shared(self):
        parts=[np.arange(4),np.arange(4,8)]
        tree,which=tree_order(parts)
        self.assertEqual(len(tree),7)
        a=np.array([1.,-1.,1.,-1.])/2
        b=np.array([1.,1.,-1.,-1.])/2
        m=np.array([np.r_[np.cos(th)*a,np.sin(th)*b] for th in [np.pi/8,np.pi/4,3*np.pi/8]])
        w,u=quantize(m,tree,5)
        np.testing.assert_allclose(m,u,atol=5.e-13,rtol=0.)
        np.testing.assert_array_equal(w[:,which>=0],np.tile(w[0,which>=0],(3,1)))
        self.assertEqual(len(np.unique(w[:,which<0],axis=0)),3)

    def test_snap_is_unit_and_width_aware(self):
        p=PairBasis(12);a=IslandBank(np.eye(len(p.i)),p,4)
        V=np.full((2,p.n),1./np.sqrt(p.n))
        X=a.snap(V,2)
        np.testing.assert_allclose(np.sum(X*X,axis=1),1.,atol=5.e-13)
        self.assertEqual(len(np.unique(np.count_nonzero(X,axis=1))),1)
        self.assertEqual(np.count_nonzero(X[0]),8)
        Y=a.snap(V,3)
        np.testing.assert_allclose(Y,V,atol=5.e-13)
        self.assertEqual(len(a.parts),3)

    def test_packed_local_psd(self):
        p=PairBasis(3)
        F=p.feature(np.eye(3))
        m=F.T@np.diag([8.,3.,1.])@F
        g,w,x=recalc(m,p,np.eye(3),2)
        np.testing.assert_allclose(g,73.)
        np.testing.assert_allclose(x,w.T@F)
        np.testing.assert_allclose(np.linalg.norm(m-x.T@x),1.)

if __name__=='__main__':unittest.main()
