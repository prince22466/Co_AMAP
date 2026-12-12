import unittest
import numpy as np
from hop import transform
from pilot import center
from refit import checks,refit
from scipy.spatial.distance import pdist

class TestPolish(unittest.TestCase):
    def test_isometry(self):
        p=np.array([[.51,.51,0],[1.53,.51,0],[.51,1.53,0],[1.53,1.53,0]])
        for m in ("cluster","reflected"):
            q=transform(p,1,m,.05)
            self.assertTrue(np.allclose(pdist(q[:,:2]),pdist(p[:,:2])))
            r=refit(center(q,3.),3.,.18)
            self.assertIsNotNone(r)
            self.assertTrue(all(c["reason"]=="ok" for c in checks(r[1]).values()))

if __name__=="__main__":
    unittest.main()
