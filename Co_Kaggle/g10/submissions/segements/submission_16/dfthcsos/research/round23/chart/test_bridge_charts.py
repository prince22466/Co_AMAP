import unittest
import numpy as np
from bridge_charts import grow_patches, bridge_rows
from quantized_pursuit import PairBasis
from transplant import choose,make_chart

class TestPatches(unittest.TestCase):
    def test_packed_target_localizes_connected_support(self):
        pair=PairBasis(6)
        H=np.eye(len(pair.i))*.001
        ident=np.flatnonzero(np.isin(pair.i,[1,3,5])&np.isin(pair.j,[1,3,5]))
        H[np.ix_(ident,ident)]+=1
        sets,credit,total=grow_patches(H,pair,1,3,H.size,1)
        np.testing.assert_array_equal(sets,np.array([[1,3,5]]))
        self.assertAlmostEqual(credit[0],np.square(H[np.ix_(ident,ident)]).sum())
        self.assertLessEqual(credit[0],total)

    def test_bridges_preserve_physical_support_and_span(self):
        pair=PairBasis(6)
        n=len(pair.i)
        x=np.random.default_rng(42).standard_normal((n,n))
        H=x@x.T
        active=[1,3,5]
        for angle in [0.,.31]:
            u=bridge_rows(H,pair,active,6,angle)
            np.testing.assert_allclose(np.linalg.norm(u,axis=1),1)
            np.testing.assert_array_equal(u[:,[0,2,4]],0)
            self.assertEqual(np.linalg.matrix_rank(pair.feature(u)),6)
    def test_matched_local_transplant_uses_addback(self):
        target=np.diag([4.,3.,1.])
        previous=np.array([[[1.,0.,0.]],[[0.,1.,0.]]])
        d,q=make_chart(np.array([[0.,2.,0.],[1.,0.,0.]]))
        gain,w=choose(q@target@q.T,q,previous,0,d,1)
        self.assertAlmostEqual(gain,16.)
        np.testing.assert_allclose(w.T@np.array([[0.,2.,0.],[1.,0.,0.]]),[[2.,0.,0.]])

if __name__=="__main__":
    unittest.main()
