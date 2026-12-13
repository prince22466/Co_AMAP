"""Small conflict-graph controls, including mixed donor selection."""
import itertools
import unittest
import numpy as np
from mobile import selection
from pilot import margin
from refit import checks

class TestExchange(unittest.TestCase):
    def test_combine(self):
        p=np.array([[.5,.5,0],[1.5,.5,0]])
        q=np.array([[.5,.5,0],[.5,1.5,0]])
        new,k=selection(p,q,0.)
        self.assertEqual(len(new),3)
        self.assertTrue(0<k<len(new))
        self.assertTrue(all(r["reason"]=="ok" for r in checks(new).values()))

    def test_compare_to_exhaustive(self):
        rng=np.random.default_rng(815)
        for s in (0.,.025,.075):
            for _ in range(10):
                p=rng.uniform(0,2,(4,3))
                q=rng.uniform(0,2,(4,3))
                best=0
                for l in itertools.product((False,True),repeat=4):
                    for r in itertools.product((False,True),repeat=4):
                        ii=np.flatnonzero(l)
                        jj=np.flatnonzero(r)
                        i,j=np.array(list(itertools.product(ii,jj)),int).reshape(-1,2).T
                        if all(margin(p[i],q[j])>=-s-2e-8):
                            best=max(best,len(ii)+len(jj))
                new,_=selection(p,q,s)
                self.assertEqual(len(new),best)

if __name__=="__main__":
    unittest.main()
