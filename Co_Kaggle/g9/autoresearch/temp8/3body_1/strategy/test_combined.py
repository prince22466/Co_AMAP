import unittest
import numpy as np
from combined import combine

class TestProjection(unittest.TestCase):
    def test_overlap_not_double_counted(self):
        # The two strongest single seeds overlap entirely. Best pair uses
        # the weaker disjoint seed, not the top two individual totals.
        gains=np.array([[.2,.7,0.],[.3,.6,0.],[0,0,.4]])
        result,ids=combine(gains,2)
        self.assertAlmostEqual(result,1.3)
        self.assertIn(2,ids)

    def test_three(self):
        result,ids=combine(np.eye(4),3)
        self.assertEqual(len(set(ids)),3)
        self.assertEqual(result,3.)

if __name__=="__main__":
    unittest.main()
