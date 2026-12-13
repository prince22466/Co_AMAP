import unittest
import numpy as np
from itertools import product
from graft import seed_search,violation
from refit import checks,refit
from pilot import center

class TestGraft(unittest.TestCase):
    def test_complementary_holes(self):
        p=np.array([[x+.5,y+.5,0] for x,y in product(range(3),repeat=2)])
        tested,opts=seed_search([(8,p[1:]),(7,p[:-2])],8,3.2)
        self.assertGreater(tested,0)
        self.assertTrue(opts)
        best=opts[0][2]
        self.assertAlmostEqual(violation(best,3.2),0.,places=8)
        out=refit(center(best,3.2),3.2,.11)
        self.assertIsNotNone(out)
        self.assertTrue(all(c["reason"]=="ok" for c in checks(out[1]).values()))

if __name__=="__main__":
    unittest.main()
