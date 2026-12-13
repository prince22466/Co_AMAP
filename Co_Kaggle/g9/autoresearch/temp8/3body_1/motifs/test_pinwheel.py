import unittest
import numpy as np
from pinwheel import compose,grid,normalize
from refit import checks

class TestMotif(unittest.TestCase):
    def test_fill_center(self):
        # Four 2-by-1 blocks plus a single central tile tile the 3x3 box.
        p,a,b=normalize(np.array([[.5,.5,0],[1.5,.5,0]]))
        q=compose(p,a,b,grid(1))
        self.assertEqual(len(q),9)
        for r in checks(q).values():
            self.assertEqual(r["reason"],"ok")
            self.assertAlmostEqual(float(r["side"]),3.,places=6)

if __name__=="__main__":
    unittest.main()
