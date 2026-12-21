import unittest
import numpy as np
from coverage_deficit import degree, pooled_stats

class Tests(unittest.TestCase):
    def test_degree_counts_once(self):
        keys=np.array([[0,1],[0,2],[0,1],[2,2]])
        np.testing.assert_array_equal(degree(keys,np.array([3.,7.]),3),[3,7,10])
    def test_classification(self):
        class Pair:
            n=3
            i,j=np.tril_indices(n)
        t=np.zeros((6,6))
        # missing even though both diagonal feature labels are present
        t[0,2]=t[2,0]=1.
        # missing because both labels involve orbital 2, which never appears
        t[5,5]=3.
        support=np.array([[[1,0,0]],[[0,1,0]]],dtype=bool)
        r=pooled_stats(t,Pair,support,2)
        self.assertAlmostEqual(r["group_floor_Ha"],np.sqrt(11.))
        self.assertEqual(r["missing_Ha_squared_by_absent_labels"],[2,0,9])
        self.assertEqual(r["optimistic_minimum_touched_orbitals"],2)
        self.assertEqual(r["greedy_ideal_repair_trace"][0]["orbital"],2)
        self.assertEqual(r["greedy_ideal_repair_trace"][1]["remaining_floor_Ha"],0.)
if __name__=="__main__":
    unittest.main()
