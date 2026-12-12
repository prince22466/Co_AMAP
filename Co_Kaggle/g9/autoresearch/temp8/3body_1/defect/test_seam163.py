import unittest
import numpy as np
from seam163 import page,sliding_page,trial
from refit import checks

class TestDefect(unittest.TestCase):
    def test_shoulders_disjoint(self):
        for fn in (lambda s,t:page(7.91,(.35,.5),s,.4,t),
                   lambda s,t:sliding_page(7.91,.35,.5,s,.4,t)):
            low,high=fn(-1,-.075),fn(1,.075)
            self.assertGreater(min(len(low),len(high)),0)
            q=np.r_[low,high]
            q[:,:2]*=1+1e-10
            self.assertTrue(all(c["reason"]=="ok" for c in checks(q).values()))

    def test_bridge_has_certified_control(self):
        r,q=trial((7.91,0.,.025,.15,.35,.25,0.,True))
        self.assertGreater(r["count"],0)
        q[:,:2]*=1+1e-10
        self.assertTrue(all(c["reason"]=="ok" for c in checks(q).values()))

if __name__=="__main__":
    unittest.main()
