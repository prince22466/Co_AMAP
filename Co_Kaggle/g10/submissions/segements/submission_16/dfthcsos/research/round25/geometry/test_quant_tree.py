"""Finite FeMoCo chart test with general synthetic orbital rays."""
import unittest
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import quantize
from quant_tree import learn,depth

class TestTree(unittest.TestCase):
    def test_root_order_and_quantization(self):
        r=np.random.default_rng(16);u=r.normal(size=(153,17))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        a,b=learn(u**2,np.ones(len(u)),np.pi/64,.5,.08,.03)
        self.assertEqual(len(a),16)
        self.assertEqual(set(a[:,1].tolist()),set(range(1,17)))
        self.assertGreaterEqual(b,depth(a))
        words,phase=quantize(u,a,7)
        np.testing.assert_allclose(phase,reconstruct_u_vectors(words/64,a),atol=5.e-15)
        self.assertGreater(float(np.min(np.sum(phase*u,axis=1))),.99)

if __name__=="__main__":
    unittest.main()
