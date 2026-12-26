"""Small causal/timing/interface regressions for interventional decomposition."""
import unittest
import numpy as np
from predictor import design,stream,std,FEATURES
class Test(unittest.TestCase):
 def setUp(self):
    self.X=np.zeros((12,3,43));x=self.X;x[:,:,0]=295;x[:,:,5]=.22;x[:,:,6]=.55;x[:,:,8]=294.9;x[:,:,9]=294.8;x[:,:,10]=294.8;x[:,:,11]=.1;x[:,:,12]=.01;x[:,:,21]=270;x[:,:,22]=10.;x[:,:,23]=.5;x[:,:,24]=1/3
    self.G=np.ones((12,18));self.G[:,6]=350;self.G[:,4]=7
    self.a=np.zeros((12,3,9));a=self.a;a[:,:,1]=.9;a[:,:,2]=1;a[:,:,6]=1;a[:,:,8]=1;a[:,:,3]=1;a[:,:,5]=.3
    self.ahu=np.array([0,0,0])
 def test_candidate_delta_exact(self):
    x,g,a=self.X,self.G,self.a;b=a.copy();b[:,1,1]=-.9
    d,pa,mode=design(x,g,a,self.ahu);_,pb,_=design(x,g,b,self.ahu)
    Z,_,_=design(x,g,x[:,:,25:34],self.ahu);W=np.arange(Z.shape[-1])/30.;offset=Z@W
    np.testing.assert_allclose((pb+offset)-(pa+offset),pb-pa,atol=1.e-12)
    self.assertTrue(np.all(pa[:,1]>pb[:,1]));np.testing.assert_equal(mode,np.full((12,3),2));np.testing.assert_allclose(pa[:,[0,2]],pb[:,[0,2]])
 def test_two_step_causality(self):
    x,g,a=self.X,self.G,self.a;Z,b,_=design(x,g,a,self.ahu);y=x[:,:,0].copy();w=np.zeros(len(FEATURES));raw=stream(Z,b,y,w)
    yy=y.copy();yy[5:]+=1.;alt=stream(Z,b,yy,w)
    # Forecast issued at 3 and 4 cannot use the measurement arriving at 5.
    np.testing.assert_array_equal(raw[:5],alt[:5]);self.assertGreater(np.max(np.abs(raw[5]-alt[5])),0.)
    # Candidate must be passed explicitly; changing future candidate cannot affect past predictions.
    aa=a.copy();aa[7:,:,2]=0.;zz,bb,_=design(x,g,aa,self.ahu);new=stream(zz,bb,y,w);np.testing.assert_array_equal(raw[:7],new[:7])
 def test_missing_data_fail_closed(self):
    z,b,_=design(self.X,self.G,self.a,self.ahu);z=std(z,np.zeros(z.shape[-1]),np.ones(z.shape[-1]));z[2,0]=np.nan
    o=stream(z,b,self.X[:,:,0],np.zeros(z.shape[-1]));self.assertTrue(np.isnan(o[2,0]));self.assertTrue(np.isfinite(o[3:]).all())
if __name__=='__main__':unittest.main()
