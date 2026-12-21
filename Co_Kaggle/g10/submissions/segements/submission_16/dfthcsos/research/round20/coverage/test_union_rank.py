import unittest
import numpy as np
from union_rank import solve

class TestUnionRank(unittest.TestCase):
    def test_exact_diagonal(self):
        t = np.diag([4., 3., 2.])
        f = np.eye(3)[:2]
        r = solve(t, f, [1, 2])
        self.assertAlmostEqual(r["floor_by_rank_Ha"]["1"], np.sqrt(13))
        self.assertAlmostEqual(r["floor_by_rank_Ha"]["2"], 2.)
        self.assertAlmostEqual(r["cross_Ha"], 0.)
    def test_cross_subspace(self):
        t = np.array([[2., 1.], [1., 2.]])
        r = solve(t, np.array([[1., 0.]]), [1])
        self.assertAlmostEqual(r["floor_by_rank_Ha"]["1"], np.sqrt(6))
        self.assertAlmostEqual(r["cross_Ha"], np.sqrt(2))
        self.assertAlmostEqual(r["both_outside_Ha"], 2.)
if __name__ == "__main__":
    unittest.main()
