"""Small exact molecular Gram fixtures for the primal and dual arithmetic."""
import unittest
import numpy as np
from angle_screen import Problem
from fixed_atoms_fit import BlockFit, project_psd


class MolecularFixture:
    vectors=Problem.vectors
    def __init__(self):
        self.a,self.b=np.tril_indices(4)
        self.scale=np.where(self.a==self.b,1.,np.sqrt(2))
        self.w=np.eye(2)[None,:,:]
        self.target=np.zeros((len(self.a),len(self.a)))
        # The third original orbital cannot arise from the fixed projectors
        # e0e0.T and e1e1.T.
        index=np.flatnonzero((self.a==2)&(self.b==2))[0]
        self.target[index,index]=1.


class BlockFitTest(unittest.TestCase):
    def test_psd_projection(self):
        x=np.array([[2.,0.],[0.,-3.]])
        np.testing.assert_array_equal(project_psd(x),[[2.,0.],[0.,0.]])
    def test_infeasible_orthogonal_fixture(self):
        p=MolecularFixture()
        edges=np.array([[0,1],[0,2],[0,3]])
        words=np.array([[0,0,0],[32,0,0]])
        f=BlockFit(p,words,edges,7)
        self.assertAlmostEqual(np.sqrt(f.norm2),np.sqrt(3.))
        f.tile(0)
        self.assertAlmostEqual(np.sqrt(f.norm2),1.)
        np.testing.assert_allclose(f.Y,np.zeros((1,2,2)),atol=1e-14)
        direct=f.reconcile()
        self.assertAlmostEqual(direct["direct_primal_error2"],1.)
        self.assertGreater(direct["direct_dual_lower_error2"],.9999999)
        self.assertLess(direct["direct_dual_max_projected_eigenvalue"],-1e-9)

if __name__=="__main__":
    unittest.main()
