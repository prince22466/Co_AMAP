"""Cross-check the four-group objective, affinity, and b7 acceptance."""
import numpy as np
from quantized_pursuit import PairBasis
from coupled_retract import fit_local, gram, group_obj, x_from
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from paired_profile import project
from cohort_profile import affinity, cluster, solve


def check():
    rng=np.random.default_rng(90740)
    n=10;r=4;b=5;c=3;d=n*(n+1)//2
    p=PairBasis(n)
    edges=np.column_stack((np.zeros(n-1,dtype=int),np.arange(1,n)))
    q=rng.integers(128,size=(r,b,n-1)); h=np.pi/64.
    rr=rng.normal(size=(d,d));target=(rr+rr.T)/2.
    w0=rng.normal(scale=.13,size=(r,b,c))
    a=q*h
    pre=reconstruct_u_vectors(q.reshape(r*b,n-1)/64.,edges).reshape(r,b,n)
    vv,ww,xx=fit_local(pre,w0,target,p,200)
    v,u,w,x,tape,stats=project(a,target,p,edges,w0,inner=200,full=True)
    np.testing.assert_allclose(v,vv,atol=2.e-8,rtol=0.)
    np.testing.assert_allclose(u,pre,atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(x_from(u,w,p),x,atol=2.e-13,rtol=0.)
    gval,g=project(a,target,p,edges,w,inner=200)
    np.testing.assert_allclose(v,gval,atol=2.e-8,rtol=0.)
    for _ in range(10):
        direction=rng.normal(size=a.shape);direction/=np.linalg.norm(direction)
        step=1.e-5
        plus,_=project(a+step*direction,target,p,edges,w,inner=200)
        minus,_=project(a-step*direction,target,p,edges,w,inner=200)
        fd=(plus-minus)/(2*step)
        np.testing.assert_allclose(fd,np.vdot(g,direction),atol=5.e-6,rtol=0.)
    print("PASS: four-group compressed cross-fit matches direct fits and finite differences")
    O=np.asarray([np.linalg.qr(rng.normal(size=(c,c)))[0] for i in range(r)])
    res=target-gram(x)
    s,i=affinity(u,x,res,p)
    ss,ii=affinity(u,O@x,res,p)
    np.testing.assert_allclose(s,ss,atol=2.e-12,rtol=0.)
    np.testing.assert_allclose(i,ii,atol=2.e-12,rtol=0.)
    blocks=cluster(s,i,3)
    assert sorted(k for b0 in blocks for k in b0)==list(range(r)) and max(map(len,blocks))==3
    assert (cluster(ss,ii,3)==blocks)
    print("PASS: residual-normal affinity is gauge invariant and forms disjoint cohorts")
    out,st=solve(q,w0,target,p,edges,h,9,10,20,True,6.)
    e,nw,y,ww,z,_,_=out
    assert st["offers"] and np.all((0<=nw)&(nw<128))
    assert e<v-1.e-7
    np.testing.assert_allclose(e,group_obj(z,target),atol=2.e-12,rtol=0.)
    print("PASS: multi-wave b7 proposal is legal and independently descends true chemistry")


if __name__=="__main__":
    check()
