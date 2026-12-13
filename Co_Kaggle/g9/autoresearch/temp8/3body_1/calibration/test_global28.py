import unittest
import numpy as np
from global28 import generate
from pilot import center,half

class TestGlobal(unittest.TestCase):
    def test_seed_shapes_and_replay(self):
        for m in ("latin","staggered","fault"):
            for k in (0,11):
                q=generate(m,k)
                self.assertEqual(q.shape,(28,3))
                self.assertEqual(len(np.unique(q[:,:2],axis=0)),28)
                self.assertTrue(np.allclose(q,generate(m,k)))
                p=center(q,8.)
                h=half(p[:,2,None])
                self.assertTrue(np.all((p[:,:2]-h)>=0.))
                self.assertTrue(np.all((p[:,:2]+h)<=8.))

if __name__=="__main__":
    unittest.main()
