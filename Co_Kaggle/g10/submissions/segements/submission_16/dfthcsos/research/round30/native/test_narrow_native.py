"""Known-answer checks for the fixed physical FeMoCo row-budget diagnostic."""
import unittest
import numpy as np
from scipy.linalg import norm
from narrow_native import basis, complementary, compress, witness
from native_group_control import choose_cover


class TestNarrowNative(unittest.TestCase):
    def test_schur_greedy_matches_repeated_direct_projection(self):
        rng=np.random.default_rng(1284)
        F=rng.normal(size=(8,13))
        F[6]=.9*F[4]+.1*F[6]
        Y=rng.normal(size=(3,13))
        g=F@F.T
        z=F@Y.T
        previous=list(range(len(F)))
        for _ in range(4):
            scores=[]
            for j in previous:
                ids=[i for i in previous if i!=j]
                f=F[ids]
                p=np.linalg.solve(f@f.T,f@Y.T).T@f
                scores.append(norm(Y-p))
            previous.pop(int(np.argmin(scores)))
        np.testing.assert_array_equal(compress(g,z,4,"conditional",rng),previous)

    def test_whole_group_coverage_prefers_complement(self):
        coverage=np.array([[.9,0.],[.8,0.],[0.,.75]])
        keep,capture=choose_cover(coverage,np.ones(2),2)
        np.testing.assert_array_equal(keep,[0,2])
        self.assertAlmostEqual(capture,.825)

    def test_complement_preserves_quota_and_recovers_retired_signal(self):
        F=np.eye(9).reshape(3,3,9)
        teachers=np.eye(9)[[6,7,8]].reshape(3,1,9)
        H=np.diag([4.,2.,1.,3.,3.,1.,10.,9.,8.])
        parents=np.array([0,1])
        core=np.zeros((2,1),dtype=int)
        local, val=complementary(H,F,teachers,parents,core,2)
        np.testing.assert_array_equal(local,[[0,1],[3,4]])
        self.assertAlmostEqual(val["one_sided_squared_decrease"],13.)
        union, val=complementary(H,F,teachers,parents,core,2,True)
        np.testing.assert_array_equal(union,[[0,6],[3,7]])
        self.assertEqual(val["transferred_count"],2)
        self.assertEqual(val["retired_source_count"],2)
        Q0,_=basis(F[:,0,:][parents])
        Q1,_=basis(F.reshape(9,9)[union.ravel()])
        self.assertAlmostEqual(val["one_sided_squared_decrease"],
                               norm(H@Q1)**2-norm(H@Q0)**2)


    def test_span_projection_retains_cross_term(self):
        H=np.array([[3.,0.,1.],[0.,2.,-2.],[1.,-2.,4.]])
        F=np.array([[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
        rec=witness(H,F)
        self.assertEqual(rec["rank"],2)
        self.assertAlmostEqual(rec["E2_span_floor_Ha"],np.sqrt(2*(1+4)+16))
        self.assertLess(rec["max_observed_projection_error"],1e-14)
        full=witness(H,np.eye(3))
        self.assertLess(full["E2_span_floor_Ha"],1e-14)


if __name__=="__main__":
    unittest.main()
