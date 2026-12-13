"""Small fixed-angle MIP feasibility and distinct-axis switch controls."""
import unittest
import numpy as np
from switch import matrix
from refit import checks

class TestSwitch(unittest.TestCase):
    def test_two_face_choices(self):
        p=np.array([[.57,.58,0],[1.53,1.52,0]])
        for stress in (False,True):
            status,q,a,b=matrix(p,2.1,.15,1,1.,stress)
            self.assertEqual((status,a,b),(0,1,1))
            self.assertTrue(all(c["reason"]=="ok" for c in checks(q).values()))

    def test_impossible_bound(self):
        p=np.array([[.51,.51,0],[1.49,.51,0]])
        status,q,_,_=matrix(p,1.9,.45,10,1.,True)
        self.assertEqual(status,2)
        self.assertIsNone(q)

if __name__=="__main__":
    unittest.main()
