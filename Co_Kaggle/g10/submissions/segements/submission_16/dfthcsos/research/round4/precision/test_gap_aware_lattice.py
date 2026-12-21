"""Finite-difference check for the gap derivative's sign and wall scaling."""
import unittest
import numpy as np
from gap_aware_lattice import effective_operator, spectral_metrics


class EffectiveDerivativeTest(unittest.TestCase):
    def test_signed_gap_influence_matches_finite_differences(self):
        h=np.array([[.75,.22,-.01],[.22,-.61,-.03],[-.01,-.03,.15]])
        d=np.array([[.071,-.042,-.031],[-.042,.09,.024],[-.031,.024,-.017]])
        l2=293.5
        ebase=3.0
        args=spectral_metrics(h,l2,ebase)
        expected=float(np.sum(effective_operator(*args)*d))
        eps=1e-5
        fd=(spectral_metrics(h+eps*d,l2,ebase)[2]-
            spectral_metrics(h-eps*d,l2,ebase)[2])/(2*eps)
        self.assertAlmostEqual(expected,fd,places=7)

    def test_negative_eigenvalue_makes_gap_larger(self):
        a=spectral_metrics(np.diag([-0.5,0.3]),294.,3.0)
        b=spectral_metrics(np.diag([-0.6,0.3]),294.,3.0)
        self.assertAlmostEqual(b[1]-a[1],0.2)
        self.assertGreater(b[2],a[2])


if __name__=="__main__":
    unittest.main()
