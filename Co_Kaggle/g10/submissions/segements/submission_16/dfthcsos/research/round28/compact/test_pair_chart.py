"""Small known-answer controls for compact FeMoCo geometry and obstruction."""
import unittest
import numpy as np
from quantized_pursuit import PairBasis,quantize
from coupled_pair_chart import Geometry,fit,pair_hadamard
from pair_support_certificate import toy

class PairChart(unittest.TestCase):
    def test_exact_paired_tree(self):
        p=PairBasis(8)
        g=Geometry(p)
        weights=np.where(g.isdiag,1.,2.)
        target=np.diag(weights)
        diag=np.diag(weights[g.diag])
        H,U,E,info=pair_hadamard(target,g)
        self.assertEqual(len(info['rotated_pairs']),4)
        self.assertGreater(info['crossgain'],0.)
        new,arc=quantize(g.build(np.arange(g.sz),g.sz,'plus')@U,E,3)
        np.testing.assert_allclose(arc,g.build(np.arange(g.sz),g.sz,'plus')@U,rtol=0.,atol=5.e-13)
        np.testing.assert_allclose(H,H.T,rtol=0.,atol=5.e-13)
        self.assertLess(float(np.linalg.norm(diag)),float(np.linalg.norm(H[g.diag])))

    def test_positive_optimal_rank(self):
        A=np.array([[4.,0.,0.],[0.,2.,0.],[0.,0.,-1.]])
        x,gram=fit(A,1)
        np.testing.assert_allclose(gram,np.diag([4.,0.,0.]))
        _,gram=fit(A,3)
        np.testing.assert_allclose(gram,np.diag([4.,2.,0.]))

    def test_support_certificate(self):
        toy()

if __name__=='__main__':unittest.main()
