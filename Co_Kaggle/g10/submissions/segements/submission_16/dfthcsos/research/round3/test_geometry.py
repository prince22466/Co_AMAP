"""Small verifiable checks for the original FeMoCo projection diagnostics."""
import unittest
import numpy as np
from coord_channels import offset_chart, top_psd
from tensor_geometry import check_small


class GeometryTests(unittest.TestCase):
    def test_native_offset_axis(self):
        for x in (np.array([-2., 4., 7.]), np.zeros(3), np.array([-1.,0.,0.])):
            q=offset_chart(x)
            np.testing.assert_allclose(q.T@q,np.eye(3),atol=1e-14)
            np.testing.assert_allclose(x@q,[np.linalg.norm(x),0,0],atol=1e-14)

    def test_exact_coordinate_projection(self):
        rho=np.random.default_rng(411)
        p,b,k=11,5,3
        q=np.linalg.qr(rho.normal(size=(p,b)),mode="reduced")[0]
        a=rho.normal(size=(p,p)); a=(a+a.T)/2
        old=rho.normal(size=(b,k))
        new=top_psd(q.T@a@q,k,np.ones(b,dtype=bool))
        self.assertLessEqual(np.linalg.norm(a-q@new@new.T@q.T),np.linalg.norm(a-q@old@old.T@q.T))

    def test_projector_tangent(self):
        check_small()


if __name__=="__main__":
    unittest.main()
