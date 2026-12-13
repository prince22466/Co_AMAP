import unittest
import numpy as np
from adjacent import starts
from refit import checks,refit

class TestAdjacent(unittest.TestCase):
    def test_insert(self):
        p=np.array([[.51,.51,0],[1.53,.51,0],[.51,1.53,0]])
        trials=starts(p,4,2.2)
        self.assertTrue(trials)
        r=refit(trials[0][2],2.2,.17)
        self.assertIsNotNone(r)
        self.assertTrue(all(c["reason"]=="ok" for c in checks(r[1]).values()))

    def test_remove(self):
        p=np.array([[.51,.51,0],[1.53,.51,0],[.51,1.53,0],[1.53,1.53,0]])
        trials=starts(p,3,2.2)
        self.assertTrue(trials)
        self.assertTrue(all(len(q)==3 for _,_,q in trials))

if __name__=="__main__":
    unittest.main()
