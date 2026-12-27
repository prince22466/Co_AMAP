"""Small nonphysical transition regression checks and microtimings."""
import importlib, sys, time, unittest
from pathlib import Path
import numpy as np
from patch_transition import patch_source as trans
import test_patch_occ as t
m0=t.old;m1=t.new;m2=t.load(trans(t.patch_source(t.src)),'v76_triangular_occ')
class TransitionTests(unittest.TestCase):
 def test_mass(self):
    rng=np.random.default_rng(42);maxerr=0.
    for R,A,B in [(3,0,12),(1,3,150),(2,31,2),(4,16,15),(9,17,17),(12,90,100),(2,12,0)]:
        Q=A+1;old=np.arange(Q)[None,:]+np.zeros((R,1),int)
        q=rng.random((R,Q));q/=q.sum(-1,keepdims=True)
        p=rng.random((R,Q,3));p/=p.sum(-1,keepdims=True)
        ln=10**rng.uniform(-5,3,(R,Q));lp=10**rng.uniform(-4,3,(R,Q))
        j,idx=m2._v76_transition_mass(q,A,B,old,p,ln,lp)
        d=np.arange(B+1)[None,:]-np.arange(Q)[:,None];K=np.maximum(np.abs(d)-1,0);norm=np.ones((R,Q))
        if A:
            mag=np.arange(1,A+1)
            dep=np.exp(np.clip(m0.log_poisson(mag[None,None,:]-1,ln[...,None]),-700.,0.))*(mag[None,None,:]<=old[...,None])
            norm=np.where(old>0,np.maximum(dep.sum(-1),1e-300),1.)
        wneg=np.exp(np.clip(m0.log_poisson(K[None,:,:],ln[...,None]),-700.,0.))/norm[...,None];wpos=np.exp(np.clip(m0.log_poisson(K[None,:,:],lp[...,None]),-700.,0.))
        ref=q[...,None]*(p[...,0,None]*wneg*(d<0)+p[...,1,None]*(d==0)+p[...,2,None]*wpos*(d>0))
        np.testing.assert_array_equal(idx,d+A)
        np.testing.assert_allclose(j,ref,rtol=3e-15,atol=0.)
        np.testing.assert_array_equal(j==0,ref==0)
 def test_timing_parity(self):
    rng=np.random.default_rng(39)
    for R,A,B in [(8,0,67),(8,12,16),(8,40,44),(16,72,80),(4,120,125)]:
        q=m0.initial_dist(R,A);c=rng.random((R,13)).astype(np.float32)
        mod=m0.V72_ARTIFACT['base_filter']['transition_model']
        likes=rng.random((R,A+B+1));args=(q,A,B,c,mod,likes)
        times=[];out=[]
        for m in [m0,m1,m2]:
            t0=time.perf_counter();val=m.v72_trajectory_capture_transition(*args);times.append(round((time.perf_counter()-t0)*1000,3));out.append(val)
        for val in out[1:]:
            self.assertEqual(val[1],out[0][1])
            for i in [0,2]:
                np.testing.assert_allclose(val[i],out[0][i],rtol=3e-12,atol=1e-13)
                np.testing.assert_array_equal(val[i]==0,out[0][i]==0)
        print(f'R={R} {A}->{B}: baseline,band,band+tri (ms), single noisy call: {times}',flush=True)
if __name__=='__main__':unittest.main(verbosity=2)
