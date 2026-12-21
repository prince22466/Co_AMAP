import unittest
import numpy as np
from quantized_pursuit import PairBasis
from joint_orbitals import gradient, optimize, pursue, reassign, weighted_residual


class JointTests(unittest.TestCase):
    def test_pursuit_two_orthogonal_channels(self):
        pair=PairBasis(4)
        vec=np.array([[1.,0.,0.,0.],[0.,2.,0.,0.]])
        vec/=np.linalg.norm(vec,axis=1,keepdims=True)
        y=pair.feature(vec)*np.array([[2.],[1.]])
        u=pursue(pair,y,2)
        r,_=weighted_residual(pair,u,y)
        self.assertLess(np.linalg.norm(r),1e-10)

    def test_shared_noncommuting_descent(self):
        pair=PairBasis(4)
        vec=np.array([[1.,0.,0.,0.],[1.,2.,0.,0.]])
        vec/=np.linalg.norm(vec,axis=1,keepdims=True)
        y=pair.feature(vec)*np.array([[2.],[1.]])
        u=pursue(pair,y,2)
        r,_=weighted_residual(pair,u,y)
        self.assertLess(np.linalg.norm(r),.2)
        _,trace=optimize(pair,u,y,16)
        self.assertLess(trace[-1],trace[0]*.1)

    def test_capacity_exact_joint_reassignment(self):
        pair=PairBasis(4)
        u=np.eye(4).reshape(2,2,4)
        y=pair.feature(np.eye(4)[[0,2,3,1]])
        found=reassign(pair,u,y,2)
        np.testing.assert_array_equal(found,[[0,3],[1,2]])

    def test_variable_projection_gradient_and_descent(self):
        pair=PairBasis(5)
        rng=np.random.default_rng(81524)
        u=rng.normal(size=(4,5))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        y=rng.normal(size=(3,15))
        d=rng.normal(size=u.shape)
        d-=np.einsum('bi,bi->b',d,u)[:,None]*u
        val,g=gradient(pair,u,y)
        eps=1e-6
        trial=lambda a:a/np.linalg.norm(a,axis=1,keepdims=True)
        finite=(gradient(pair,trial(u+eps*d),y)[0]-gradient(pair,trial(u-eps*d),y)[0])/(2*eps)
        self.assertAlmostEqual(finite,float(np.vdot(g,d)),places=6)
        _,trace=optimize(pair,u,y,4)
        self.assertLess(trace[-1],val)
        self.assertLessEqual(max(np.diff(trace)),0.)

if __name__=='__main__':unittest.main()
