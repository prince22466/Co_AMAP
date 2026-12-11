import unittest
import numpy as np
from morph import gaps,step
from pilot import margin
from refit import checks,refit

class TestMorph(unittest.TestCase):
    def test_endpoints(self):
        rng=np.random.default_rng(383)
        a,b=rng.uniform(-2,2,(2,200,3))
        self.assertTrue(np.allclose(gaps(a,b,0.),np.linalg.norm(a[:,:2]-b[:,:2],axis=1)-1))
        self.assertTrue(np.array_equal(gaps(a,b,1.)>=0,margin(a,b)>=0))

    def test_four(self):
        p=np.array([[.46,.53,0],[1.53,.61,.05],[.52,1.58,-.03],[1.49,1.48,.02]])
        for t in (0.,.4,.75,1.):
            p,_=step(p,2.21,t)
        r=refit(p,2.21,.20)
        self.assertIsNotNone(r)
        self.assertTrue(all(x["reason"]=="ok" for x in checks(r[1]).values()))

if __name__=="__main__":
    unittest.main()
