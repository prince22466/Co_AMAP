"""Known-answer outside projection, schedule, and true word acceptance checks."""
import numpy as np
from quantized_pursuit import PairBasis
from coupled_retract import group_obj
from paired_profile import project
from overlap_span import global_guide, global_affinity, schedule, solve


def check():
    rng=np.random.default_rng(55027)
    n=12;r=6;b=6;c=3
    d=n*(n+1)//2
    p=PairBasis(n)
    edges=np.column_stack((np.zeros(n-1,dtype=int),np.arange(1,n)))
    q=rng.integers(128,size=(r,b,n-1)); h=np.pi/64.
    rr=rng.normal(size=(d,d));target=(rr+rr.T)/2.
    w0=rng.normal(scale=.13,size=(r,b,c))
    a=q*h
    base,u,w,x,tape,stats=project(a,target,p,edges,w0,inner=120,full=True)
    F=p.feature(u).reshape(r*b,d)
    Q,guide,err=global_guide(target,F)
    P=F.T@np.linalg.pinv(F.T)
    np.testing.assert_allclose(guide,target-P@target@P,atol=2.e-8,rtol=0.)
    assert err<2.e-8
    s,imp=global_affinity(u,x,target,Q,p)
    O=np.asarray([np.linalg.qr(rng.normal(size=(c,c)))[0] for i in range(r)])
    ss,ii=global_affinity(u,O@x,target,Q,p)
    np.testing.assert_allclose(s,ss,atol=2.e-11,rtol=0.)
    np.testing.assert_allclose(imp,ii,atol=2.e-11,rtol=0.)
    ns=33;g=rng.random((ns,ns));g=(g+g.T)*.5
    own=np.arange(ns)//6
    blocks,use=schedule(g,rng.random(ns),own,6,1)
    assert sorted(set(k for B in blocks for k in B))==list(range(ns))
    assert use.max()==2 and np.any(use==2) and len(blocks)==7
    seen=set()
    for B in blocks:
        assert len(B)==len(set(B))
        assert len(set(own[list(B)]))>=2
        if seen:assert seen.intersection(B)
        seen.update(B)
    out,st=solve(q,w0,target,guide,p,edges,h,12,12,24,True,6.,1.)
    e,nw,y,ww,z,_,_=out
    assert st["offers"] and np.all((0<=nw)&(nw<128))
    stages={x["stage"]:x["budget"] for x in st["stage"]}
    assert sum(stages.values())==12 and stages["true"]==stages["outside"]
    assert e<base-1.e-7
    np.testing.assert_allclose(e,group_obj(z,target),atol=2.e-12,rtol=0.)
    print("PASS: guide matches an independent projector; affinity is channel-gauge invariant")
    print("PASS: overlapping graph covers every group and never revisits more than once")
    print("PASS: equal-budget branches and independent true-b7 descent after outside-span proposals")


if __name__=="__main__":
    check()
