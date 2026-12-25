import unittest
import numpy as np
from temporal_model import init,forward,backward,loss_grad,predict,HORIZON
class TemporalTest(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(3,4,5)).astype('float32');p=init(5,4);tar=np.zeros((3,36),np.float32);tar[0,2]=1;tar[:,12:24]=rng.integers(0,2,(3,12));tar[:,24:]=tar[:,12:24];m=np.ones((3,12),bool);m[0,3:]=0
        y,ctx=forward(p,x,True);val,dy,_=loss_grad(y,tar,m);g=backward(p,x,dy,ctx)
        for k,idx in [('W',(1,2)),('W',(2,6)),('W',(3,10)),('U',(1,6)),('V',(1,3)),('b',(10,)),('O',(2,15)),('ob',(0,))]:
            v=p[k][idx];d=.002;p[k][idx]=v+d;f1=loss_grad(forward(p,x)[0],tar,m)[0];p[k][idx]=v-d;f0=loss_grad(forward(p,x)[0],tar,m)[0];p[k][idx]=v;self.assertAlmostEqual(float(g[k][idx]),(f1-f0)/(2*d),delta=.00015,msg=k)
    def test_monotonic_and_finite(self):
        p=init(5,8);a,b,c=predict(p,np.zeros((3,12,5),np.float32));self.assertTrue(np.all(np.diff(a,axis=1)>=0));self.assertTrue(np.all((a>=0)&(a<=1)));self.assertTrue(np.all((b>=0)&(b<=1)));self.assertTrue(np.all(c>0))
    def test_shared_room_permutation(self):
        p=init(7,8);x=np.random.default_rng(12).normal(size=(5,12,7)).astype('float32');order=[3,0,4,1,2];a,b,c=predict(p,x);z=predict(p,x[order]);[(np.testing.assert_allclose(v[order],w,atol=2e-6)) for v,w in zip((a,b,c),z)]
if __name__=='__main__':unittest.main()
