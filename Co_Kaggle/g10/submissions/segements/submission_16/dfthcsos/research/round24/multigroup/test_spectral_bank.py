"""Small independent checks on the packed-geometry calculations."""
import unittest
import numpy as np
from spectral_bank import capped_psd, fit_union, grouped


class SpectralBankTest(unittest.TestCase):
    def test_capped_psd(self):
        D,z=capped_psd(np.diag([-3.,1.,2.,4.]),2)
        np.testing.assert_allclose(D,np.diag([0.,0.,2.,4.]))
        np.testing.assert_allclose(z@z.T,D)

    def test_cyclic_psd_fit_matches_full_packed_error_and_lock(self):
        rng=np.random.default_rng(42)
        f=rng.normal(size=(4,3,7))
        true=rng.normal(size=(4,3,2))
        x=(true.transpose(0,2,1)@f).reshape(-1,7)
        target=x.T@x
        initial=np.concatenate((true[:2],np.zeros((2,3,2))),axis=0)
        w1,trace1=fit_union(target,f,initial,2,lock_groups=2)
        w2,trace2=fit_union(target,f,w1,4)
        g=lambda v: (v.transpose(0,2,1)@f).reshape(-1,7)
        self.assertAlmostEqual(trace1[-1],float(np.linalg.norm(target-g(w1).T@g(w1))))
        self.assertAlmostEqual(trace2[-1],float(np.linalg.norm(target-g(w2).T@g(w2))))
        np.testing.assert_allclose(w1[:2],initial[:2],rtol=0,atol=2e-14)
        self.assertLess(trace2[-1],trace1[-1]+1e-10)

    def test_affinity_only_changes_group_assignment(self):
        s=np.stack((np.diag([1.,0.]),np.diag([0.,1.]),
                    np.diag([-.9,.2]),np.diag([0.,-1.])))
        m=np.array([4.,3.,2.,1.])
        ordered,_=grouped(s,m,2,"ordered")
        affinity,_=grouped(s,m,2,"affinity")
        self.assertEqual(ordered,[[0,1],[2,3]])
        self.assertEqual(affinity,[[0,2],[1,3]])


if __name__=="__main__":
    unittest.main()
