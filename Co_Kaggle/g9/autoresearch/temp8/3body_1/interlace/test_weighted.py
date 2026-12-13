"""Count and seam-cost controls on small graphs with exhaustive enumeration."""
import itertools
import unittest
import numpy as np
from pilot import margin
from polish_mobile import trim
from weighted import select

class TestWeighted(unittest.TestCase):
    def test_trim_control(self):
        p=np.array([[.5,.5,0],[.5,.6,0],[2.,2.,0]])
        self.assertIn((2.,2.,0.),map(tuple,trim(p,2,np.random.default_rng(42))))

    def test_exact_cost(self):
        rng=np.random.default_rng(3584)
        limit=.25
        for _ in range(24):
            p=rng.uniform(0,2,(4,3))
            q=rng.uniform(0,2,(4,3))
            k=4
            def objective(l,r):
                i,j=np.array(list(itertools.product(l,r)),int).reshape(-1,2).T
                depth=np.maximum(0,-margin(p[i],q[j]))
                return None if any(depth>limit+2e-8) else float(depth@depth)
            feasible=[]
            for n in range(5):
                for left in itertools.combinations(range(4),n):
                    for right in itertools.combinations(range(4),k-n):
                        c=objective(left,right)
                        if c is not None:
                            feasible.append(c)
            f,x=select(p,q,k,limit,2.)
            self.assertEqual(f,0)
            rows=set(map(tuple,x))
            a=[i for i,t in enumerate(p) if tuple(t) in rows]
            b=[i for i,t in enumerate(q) if tuple(t) in rows]
            self.assertAlmostEqual(objective(a,b),min(feasible),delta=1e-10)

    def test_no_solution_at_fixed_count(self):
        p=np.array([[.5,.5,0],[1.5,.5,0]])
        self.assertEqual(select(p,p,3,0.,1.),(2,None))

if __name__=="__main__":
    unittest.main()
