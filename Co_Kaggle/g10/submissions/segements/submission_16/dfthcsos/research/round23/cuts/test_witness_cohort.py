import unittest
import numpy as np
from witness_cohort import kernel, sym

class TestCohort(unittest.TestCase):
    def test_group_not_sum_of_rows(self):
        # Both rows score zero alone; together they have a positive Ritz mode.
        w=np.array([[0.,.1],[.1,0.]])
        q=np.eye(2)
        self.assertAlmostEqual(kernel(q[:,:1],w,1),0.)
        self.assertAlmostEqual(kernel(q[:,1:],w,1),0.)
        self.assertAlmostEqual(kernel(q,w,1),.01)

    def test_rank_and_psd_clipping(self):
        h=np.diag([-10.,2.,1.])
        q=np.eye(3)
        self.assertEqual(kernel(q,h,1),4.)
        self.assertEqual(kernel(q,h,2),5.)
        self.assertEqual(kernel(q,h,3),5.)

if __name__=="__main__":
    unittest.main()
