"""Small controls for the scaled separating axes and staged repair."""
import unittest
import numpy as np
from staged import axes_gap,repair
from pilot import margin
from refit import checks,refit

class TestGrowth(unittest.TestCase):
    def test_unit_equivalence(self):
        rng=np.random.default_rng(763)
        a,b=rng.uniform(-2,2,(2,40,3))
        self.assertTrue(np.allclose(axes_gap(a,b,np.ones(40),np.ones(40)),margin(a,b)))

    def test_expand_corner(self):
        p=np.array([[.51,.51,0],[1.53,.51,0],[.51,1.53,0],[1.45,1.49,.018]])
        for t in (.45,.7,.9,1.):
            p=repair(p,np.array([1.,1.,1.,t]),2.16,350,.16)
        result=refit(p,2.16,.16)
        self.assertIsNotNone(result)
        p=result[1]
        self.assertTrue(all(c["reason"]=="ok" for c in checks(p).values()))

if __name__=="__main__":
    unittest.main()
