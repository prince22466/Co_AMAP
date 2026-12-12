"""Small controls for geometry, SAT cardinality, and exact final validation."""
import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from corridor309 import refill
from pilot import center, half, margin, solve
from refit import checks, refit
from relax import relax

GRID=np.array([[.5,.5,0],[.5,1.5,0],[1.5,.5,0],[1.5,1.5,0]])

class TestSeam(unittest.TestCase):
    def test_corridor_has_useful_positive_control(self):
        p=np.array([(x+.5,y+.5,0) for x,y in itertools.product(range(3),repeat=2) if (x,y)!=(1,1)])
        with TemporaryDirectory() as d:
            common=(p,3.25,1.5,0.,.66,3.25)
            a=refill((*common,"local",Path(d),2.))
            b=refill((*common,"free",Path(d),2.))
            self.assertEqual(a["status"],2)
            self.assertEqual(b["status"],0)
            self.assertIn("offer",b)

    def test_vertical_switch(self):
        p=np.array([[.66,.52,0],[1.68,.74,0]])
        i,j,sign=np.array([0]),np.array([1]),np.array([1])
        q,overlap,wall=relax(p,2.4,500,.8,.2,vertical_joins=(i,j,sign))
        self.assertGreater(q[1,1]-q[0,1]-half(q[0,2])-half(q[1,2]),-1e-5)
        self.assertLess(max(overlap,wall),1e-5)
        self.assertLess(p[1,1]-p[0,1]-1,-.5)

    def test_exact_refit(self):
        side,fitted=refit(center(GRID,2.1),2.1,.10)
        self.assertAlmostEqual(side,2.,places=6)
        for record in checks(fitted).values():
            self.assertEqual(record["reason"],"ok")
            self.assertAlmostEqual(float(record["side"]),2.,places=6)

    def test_sat_matches_enumeration(self):
        rng=np.random.default_rng(832)
        for slack in (0.,.08,.24):
            for _ in range(12):
                p=rng.uniform(0,2,(8,3))
                graph=set()
                for i,j in itertools.combinations(range(len(p)),2):
                    if margin(p[i:i+1],p[j:j+1])[0] < -slack-2e-8:
                        graph.add((i,j))
                best=max(k for k in range(1,len(p)+1)
                         if any(all(e not in graph for e in itertools.combinations(s,2))
                                for s in itertools.combinations(range(len(p)),k)))
                self.assertEqual(solve(p,best,.5,slack,p,"sat")[0],0)
                self.assertEqual(solve(p,best+1,.5,slack,p,"sat")[0],2)

if __name__=="__main__":
    unittest.main()
