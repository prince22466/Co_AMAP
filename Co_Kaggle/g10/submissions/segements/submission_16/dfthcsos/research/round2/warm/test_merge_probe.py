import unittest
import numpy as np
from merge_probe import N,I,choose_rows,feature,gap_term,unpack
from deepen import angles
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


class MergeProbeTests(unittest.TestCase):
    def test_projected_coefficients_match_least_squares(self):
        rng=np.random.default_rng(42)
        f=rng.normal(size=(8,15))
        w=rng.normal(size=(8,4))
        keep,w1=choose_rows(f,w,5)
        expected=np.linalg.lstsq(f[keep].T,f.T@w,rcond=None)[0]
        np.testing.assert_allclose(w1,expected,rtol=1e-8,atol=1e-9)

    def test_packed_vectors_preserve_outer_product(self):
        u=np.random.default_rng(43).normal(size=(3,N))
        np.testing.assert_allclose(unpack(feature(u)),u[:,:,None]*u[:,None,:],atol=1e-14)

    def test_exact_gap_penalty_directional_derivative(self):
        rng=np.random.default_rng(44)
        z=rng.normal(size=(3,len(I)))*.001
        offset=rng.normal(size=3)
        basis=np.diag(np.linspace(-4,7,N))
        ctx=(basis,-160.,4.02,.08)
        delta=rng.normal(size=z.shape);delta/=np.linalg.norm(delta)
        val, grad=gap_term(z,offset,ctx)
        epsilon=1e-4
        fd=(gap_term(z+epsilon*delta,offset,ctx)[0]-gap_term(z-epsilon*delta,offset,ctx)[0])/(2*epsilon)
        self.assertAlmostEqual(fd,float(np.einsum("cp,cp->",grad,delta)),places=7)

    def test_angle_quantization_roundtrip(self):
        u=np.random.default_rng(42).normal(size=(4,N))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        edges=np.column_stack((np.arange(N-1),np.arange(1,N)))
        words=angles(u,edges,18)
        v=reconstruct_u_vectors(words/2**17,edges)
        np.testing.assert_allclose(v,u,atol=1e-4)


if __name__=="__main__":
    unittest.main()
