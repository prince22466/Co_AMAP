import unittest
import numpy as np
from orbit import orbit,generators
from refit import checks

class TestOrbit(unittest.TestCase):
    def test_control(self):
        for k in (2,4):
            q=orbit(generators(k),k)
            self.assertEqual(len(q),28)
            self.assertEqual(len(np.unique(np.round(q[:,:2],10),axis=0)),28)
            v=checks(q)
            self.assertTrue(all(c["reason"]=="ok" for c in v.values()))
            self.assertAlmostEqual(float(v["decimal"]["side"]),5.828427125229032,places=10)

if __name__=="__main__":
    unittest.main()
