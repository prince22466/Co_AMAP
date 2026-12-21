
import unittest
import numpy as np
from bounded_mixed import bounded, batch_deltas, bit_table
from dead_branch_completion import dead_mask
from quantized_pursuit import quantize
from compact_lookup_frontier import dfs_dims
from rebase_acceptance import tc, slots_options, orbit, J, BITS, LOW

class TestAcceptance(unittest.TestCase):
    def test_batch_sum_agrees_with_reference(self):
        # 68 physical and 60 padded rows, plus a deliberately nontrivial
        # low/high interaction over two native batches.
        rng=np.random.default_rng(632)
        table=rng.integers(0,64,size=(68,10),dtype=np.int64)
        _,fixed=dfs_dims((len(table)-1).bit_length(),BITS*J,LOW,0)
        expected=0
        for d in batch_deltas(table,J):
            _,_,r=bounded(bit_table(d,BITS),LOW,3)
            expected+=fixed+(r["trace"][-1]["mixed_toffoli"] if r["trace"] else 0)
        self.assertEqual(tc(table,True),expected)
        self.assertLessEqual(tc(table,True),tc(table,False))

    def test_address_layouts_lock_physical_quadratics(self):
        edges=np.array([[0,1],[0,2],[1,3]],dtype=np.int64)
        reference=np.zeros((20,len(edges)),dtype=np.int64)
        x=np.array([[2.,1.,0.,0.],[1.,0.,0.,1.]])
        x/=np.linalg.norm(x,axis=1)[:,None]
        w=np.stack([quantize(q*x,edges,BITS)[0] for q in (1,-1)],axis=1)
        dst=np.array([5,7])
        options=list(slots_options(reference,0,dst,w,(0,1),edges))
        self.assertGreater(len(options),1)
        decode0=orbit(w[:,0],edges)
        for ii,_,table in options:
            np.testing.assert_array_equal(np.delete(table,dst,axis=0),
                                          np.delete(reference,dst,axis=0))
            az=orbit(table[dst],edges)
            np.testing.assert_allclose(np.abs(np.sum(az*decode0[list(ii)],axis=1)),1.,atol=2.e-14)
            dead=dead_mask(table[dst],edges,BITS)
            self.assertTrue(np.all(table[dst][dead]==0))

if __name__=="__main__":
    unittest.main()
