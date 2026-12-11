import unittest
from gob106 import gobel_general,choose
from refit import checks

class TestGobel(unittest.TestCase):
    def test_formula(self):
        for a,b,n,L in ((2,4,28,5.828427125229032),(5,7,109,10.9497474693)):
            q=gobel_general(a,b)
            self.assertEqual(len(q),n)
            for test in checks(q).values():
                self.assertEqual(test["reason"],"ok")
                self.assertAlmostEqual(float(test["side"]),L,places=7)

    def test_three_distinct(self):
        p=gobel_general(5,7)
        for t in ("seam","outer","center","random"):
            self.assertEqual(len(set(choose(p,t,5))),3)

if __name__=="__main__":
    unittest.main()
