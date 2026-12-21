"""Small tests of the exact lower-bit and lossless-gauge contract."""
import unittest
from types import SimpleNamespace
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from separable_batches import fit_target, gauge_with_parity, parity_pair


class SeparableTest(unittest.TestCase):
    def test_partial_block_is_zero_and_only_mismatches_move(self):
        w=np.array([[0,1],[0,1],[0,1],[0,1],[0,1]])
        g=np.full(w.shape,-1.)
        k=np.full(w.shape,100.)
        target,risk=fit_target(SimpleNamespace(n=0),w,g,k,0,1,6,2)
        np.testing.assert_array_equal(target,[1,1,0])
        z,cost,count=parity_pair(w,0,1,g,k,6,target[np.arange(len(w))//2])
        self.assertEqual(count,1)
        self.assertAlmostEqual(risk,cost)
        np.testing.assert_array_equal(batch_deltas(z,1)[1,:,0]&1,[1,1,1,1,0])
        self.assertEqual(np.abs(w-z).sum(),1)

    def test_dead_rotation_can_preserve_parity_and_top_gauge(self):
        # A quarter turn transfers all amplitude from root to the first
        # child. The second angle is dead, but its parity is constrained.
        w=np.array([[48,1],[48,0]],dtype=np.int64)
        e=np.array([[0,1],[0,2]])
        z,err=gauge_with_parity(w,e,6,[(0,1,np.array([1,0]))],1)
        np.testing.assert_array_equal((z[:,0]^z[:,1])&1,[1,0])
        self.assertFalse(np.any(((z>>5)^(z>>4))&1))
        self.assertLess(err,1e-12)
        a=reconstruct_u_vectors(w/32,e)
        b=reconstruct_u_vectors(z/32,e)
        np.testing.assert_allclose(a[:,:,None]*a[:,None,:],b[:,:,None]*b[:,None,:],atol=1e-12)


if __name__=="__main__":
    unittest.main()
