"""Independent compressed-vs-ambient spectral block oracle."""
import unittest
import numpy as np
from scipy.linalg import qr
from orbital_exchange import block_eval
from recombine_geometry import block

class TestExchange(unittest.TestCase):
    def test_compression_without_physical_projection_error(self):
        r=np.random.default_rng(128)
        n,b,c=18,5,3
        f=r.standard_normal((b,n))
        x=r.standard_normal((n,n)); res=(x+x.T)/2
        q=qr(f.T,mode="economic")[0]
        u,s,v=np.linalg.svd(f,full_matrices=False)
        trial,fit=block_eval(q.T@res@q,f@q,c,True)
        ctrl,w,z=block(res,(u/s,v),c)
        np.testing.assert_allclose(trial,ctrl,rtol=0.,atol=2.e-13)
        np.testing.assert_allclose(fit.T@f@f.T@fit,z@z.T,atol=2.e-12)
        np.testing.assert_allclose((fit.T@f).T@(fit.T@f),z.T@z,atol=2.e-12)

if __name__=="__main__":
    unittest.main()
