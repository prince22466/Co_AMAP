import unittest
import numpy as np
from tangent import iterate,score,witness
from pilot import margin

class TestTangent(unittest.TestCase):
    def test_witness(self):
        rng=np.random.default_rng(907)
        a,b=rng.uniform(-2,2,(2,40,3))
        best=np.maximum.reduce([witness(a,b,np.full(len(a),k))[0] for k in range(4)])
        self.assertTrue(np.allclose(best,margin(a,b)))

    def test_repair(self):
        p=np.array([[.66,.59,0],[1.60,.70,.03]])
        old=score(p,2.4)
        for rank,n in (("fixed",0),("pressure",2),("random",2)):
            q,trace=iterate(p,2.4,rank,n,10,5,True)
            self.assertLess(score(q,2.4),old*.1)
            self.assertTrue(all(y[1]<=x[1] for x,y in zip(trace,trace[1:])))

if __name__=="__main__":
    unittest.main()
