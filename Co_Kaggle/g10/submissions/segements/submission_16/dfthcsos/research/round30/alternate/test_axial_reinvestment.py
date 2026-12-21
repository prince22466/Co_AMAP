"""Vectorized nearest-completion and representative coefficient-transfer checks."""
import unittest
import numpy as np
from quantized_pursuit import quantize
from asym_precision import decode,N
from axial_reinvestment import vector_nearest,duplicates
from unused_completion import complete

class KnownAnswer(unittest.TestCase):
    def test_vector_nearest_matches_general_method_including_tail(self):
        rng=np.random.default_rng(8149)
        for width in (7,8,9,15,32,75):
            a=rng.integers(0,32,(620,width),dtype=np.int64)
            for pf in (0.,.7,1.):
                mask=rng.random(a.shape)<pf
                np.testing.assert_array_equal(vector_nearest(a,mask),complete(a,mask,'nearest'))
    def test_duplicate_coefficients_aggregate_on_immovable_axis(self):
        edges=np.array([(k//2,k) for k in range(1,76)],dtype=int)
        ray=np.array([35,35,5,50,45, 70,70,6,40,40])
        U=np.eye(N)[ray]
        a=np.zeros((N+len(U),len(edges)),dtype=np.int64)
        a[N:]=quantize(U,edges,5)[0]
        W=np.arange(20,dtype=float).reshape(2,5,2)
        mask,ww=duplicates(a,edges,W)
        self.assertEqual(int(mask.sum()),3)
        v=np.square(decode(a[N:],edges,5)).reshape(2,5,-1)
        np.testing.assert_allclose(ww.transpose(0,2,1)@v,W.transpose(0,2,1)@v,rtol=0.,atol=2.e-15)
        self.assertTrue(np.all(ww.reshape(-1,2)[mask]==0))

if __name__=='__main__':unittest.main()
