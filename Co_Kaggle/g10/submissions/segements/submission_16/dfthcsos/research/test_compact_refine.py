import unittest
import numpy as np
from angle_screen import Problem
from compact_refine import State


class SmallMolecularProblem:
    # Bind the actual molecular data operations; only inputs are synthetic.
    vectors = Problem.vectors
    packed_x = Problem.packed_x
    packed_error = Problem.packed_error
    unpack = Problem.unpack
    def __init__(self):
        rng=np.random.default_rng(16)
        self.n = 6
        self.a,self.b=np.tril_indices(self.n)
        self.scale=np.where(self.a==self.b,1.,np.sqrt(2))
        self.w=rng.normal(size=(2,3,2))
        self.target=np.zeros((len(self.a),len(self.a)))


class CompactRefineTest(unittest.TestCase):
    def setUp(self):
        self.p=SmallMolecularProblem()
        self.bits=7
        self.edges=np.array([[0,1],[0,2],[1,3],[2,4],[1,5]])
        r=np.random.default_rng(18)
        self.words=r.integers(0,1<<self.bits,size=(6,len(self.edges)))
    def direct(self,words):
        u=self.p.vectors(words,self.edges,self.bits)
        x=self.p.packed_x(u)
        residual=self.p.packed_error(x)
        return u,x,residual,float(np.linalg.norm(residual)**2)
    def test_exact_low_rank_updates_and_action(self):
        state=State(self.p,self.edges,self.words.copy(),self.bits)
        update=((np.array([0,2,4]),np.array([1,0,3]),np.array([1,-1,1])),
                (np.array([1,3,5]),np.array([3,4,0]),np.array([-1,1,-1])))
        for rows,cols,signs in update:
            moved=state.words.copy()
            moved[rows,cols]=(moved[rows,cols]+signs)%(1<<self.bits)
            u,x,residual,cost=self.direct(moved)
            diff,trial=state.trial(rows,cols,signs)
            self.assertAlmostEqual(state.cost2+diff,cost,places=11)
            state.apply(trial,diff)
            np.testing.assert_array_equal(state.words,moved)
            np.testing.assert_allclose(state.u,u,atol=1e-13)
            np.testing.assert_allclose(state.x,x,atol=1e-13)
            np.testing.assert_allclose(state.r,residual,atol=1e-13)
            np.testing.assert_allclose(state.ar,state.a@state.r,atol=1e-12)
    def test_spherical_gradient(self):
        state=State(self.p,self.edges,self.words.copy(),self.bits)
        grad,_=state.grad()
        r,c=1,0
        delta=np.zeros_like(self.words,dtype=float)
        epsilon=1e-5
        delta[r,c]=epsilon
        expected=(self.direct(self.words+delta)[3]-self.direct(self.words-delta)[3])/(2*epsilon)
        # Expected derivative above is per word unit, grad is per radian.
        self.assertAlmostEqual(grad[r,c]*np.pi/(2**(self.bits-1)),expected,places=7)

if __name__=="__main__":
    unittest.main()
