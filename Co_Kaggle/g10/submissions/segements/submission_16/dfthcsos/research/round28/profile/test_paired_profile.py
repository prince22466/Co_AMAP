"""Numerical cross-check of geometry, rank-truncated fit, and acceptance."""
import numpy as np
from quantized_pursuit import PairBasis
from coupled_retract import fit_local, group_obj, x_from
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from paired_profile import project, solve, physical_basis


def check():
    rng=np.random.default_rng(4309)
    n=9;r=2;b=4;c=3
    d=n*(n+1)//2
    p=PairBasis(n)
    edges=np.column_stack((np.zeros(n-1,dtype=int),np.arange(1,n)))
    q=rng.integers(128,size=(r,b,n-1)); h=np.pi/64.
    target=rng.normal(size=(d,d));target=(target+target.T)/2.
    w0=rng.normal(scale=.13,size=(r,b,c))
    # Verify both full rank and explicitly rank-deficient Gram basis.
    f=rng.normal(size=(b,d))
    for f in (f,np.vstack((f,f[:1]))):
        a,l,v=physical_basis(f)
        np.testing.assert_allclose(a@v,f,atol=2.e-10,rtol=0.)
        np.testing.assert_allclose(v@v.T,np.eye(len(v)),atol=2.e-10,rtol=0.)
        np.testing.assert_allclose(l@f,v,atol=2.e-10,rtol=0.)
    a=q*h
    pre=reconstruct_u_vectors(q.reshape(r*b,n-1)/64.,edges).reshape(r,b,n)
    vv,ww,xx=fit_local(pre,w0,target,p,200)
    v,u,w,x,tape,stats=project(a,target,p,edges,w0,inner=200,full=True)
    np.testing.assert_allclose(v,vv,atol=2.e-8,rtol=0.)
    np.testing.assert_allclose(u,pre,atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(x_from(u,w,p),x,atol=2.e-13,rtol=0.)
    gval,g=project(a,target,p,edges,w,inner=200)
    np.testing.assert_allclose(v,gval,atol=2.e-8,rtol=0.)
    for _ in range(12):
        direction=rng.normal(size=a.shape);direction/=np.linalg.norm(direction)
        step=1.e-5
        plus,_=project(a+step*direction,target,p,edges,w,inner=200)
        minus,_=project(a-step*direction,target,p,edges,w,inner=200)
        fd=(plus-minus)/(2*step)
        np.testing.assert_allclose(fd,np.vdot(g,direction),atol=5.e-6,rtol=0.)
    out,st=solve(q,w0,target,p,edges,h,9,10,20,True,6.)
    e,nw,y,ww,z,_,_=out
    assert st["offers"] and np.all((0<=nw)&(nw<128))
    assert e<v-1.e-7
    np.testing.assert_allclose(e,group_obj(z,target),atol=2.e-12,rtol=0.)
    print("PASS: orthonormal compression and singular fallback match direct packed cross-group refits")
    print("PASS: joint projected gradient matches centered finite differences on 12 random directions")
    print("PASS: rounded coupled proposal is legal and descends actual grouped chemistry")


if __name__=="__main__":
    check()
