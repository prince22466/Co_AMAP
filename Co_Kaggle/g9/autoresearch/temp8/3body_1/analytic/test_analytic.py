"""Small exact checks for composing and independently framing layouts."""
import unittest
import numpy as np
from closure import construct,relax_contacts,side,transitions
from rect import construct as rectangle, extents
from refit import checks

class TestLift(unittest.TestCase):
    def assert_certified(self,q):
        self.assertTrue(all(r["reason"]=="ok" for r in checks(relax_contacts(q)).values()))

    def test_composed_frame_and_subdivision(self):
        p=np.array([[.5,.5,0],[1.5,.5,0],[.5,1.5,0]])
        for seq in ([("F",1),("S",2)],[("S",2),("F",1)]):
            q,L=construct(p,seq)
            n,l=len(p),side(p)+2e-8
            for op in seq:
                n,l,_=next(x for x in transitions(n,l) if x[2]==op)
            self.assertEqual(len(q),n)
            self.assertAlmostEqual(L,l,places=12)
            self.assertLessEqual(side(q),L+1e-12)
            self.assert_certified(q)

    def test_asymmetric_frame(self):
        p=np.array([[.5,.5,0],[1.5,.5,0]])
        (w,h),b=extents(p)
        q=rectangle(p,w,h,1,2,b)
        self.assertEqual(len(q),9)
        self.assertLess(side(q),3.0000001)
        self.assert_certified(q)

if __name__=="__main__":
    unittest.main()
