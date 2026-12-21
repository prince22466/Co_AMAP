import unittest
import numpy as np
from joint_quantized import objective, row_merit
from quantized_pursuit import PairBasis

class GivensGradientTest(unittest.TestCase):
    def test_exact_packed_gradients(self):
        rng=np.random.default_rng(2160)
        edges=np.array([[0,1],[1,2],[0,3]])
        theta=rng.normal(size=(6,3))
        w=rng.normal(size=(2,3,2))
        t=rng.normal(size=(10,10)); t=(t+t.T)*.5
        p=PairBasis(4)
        direction=rng.normal(size=theta.shape)
        v,g=objective(theta,w,t,edges,p,True)
        delta=1e-6
        f=lambda th:objective(th,w,t,edges,p)
        np.testing.assert_allclose(v,f(theta),atol=1e-11)
        deriv=(f(theta+delta*direction)-f(theta-delta*direction))/(2*delta)
        np.testing.assert_allclose(deriv,np.vdot(g,direction),rtol=1e-7,atol=1e-7)

    def test_exact_row_update_against_dense_recomputation(self):
        rng=np.random.default_rng(945)
        x=rng.normal(size=(4,9))
        d=rng.normal(size=9)
        w=rng.normal(size=4)
        t=rng.normal(size=(9,9)); t=(t+t.T)*.5
        v=x.T@w; r=x.T@x-t
        x1=x+np.outer(w,d)
        merit=row_merit(d[None,:],v[None,:],(r@v)[None,:],
                         np.array([w@w]),r)[0]
        np.testing.assert_allclose(merit,
             np.square(x1.T@x1-t).sum()-np.square(r).sum(),rtol=0.,atol=2e-10)

if __name__=="__main__":
    unittest.main()
