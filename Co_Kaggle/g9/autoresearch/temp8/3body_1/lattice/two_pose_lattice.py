"""Minimum-pitch checkerboard of alternating orientations, with exact-position window events."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from pilot import half
from refit import checks

GUARD=3e-8
NEAR=np.array([(i,j) for i,j in product(range(-3,4),repeat=2) if i or j])

def pitch(B,angle):
    v=NEAR@B
    thresholds=[]
    for a in (angle,-angle):
        b=np.where(NEAR.sum(axis=1)%2,-a,a)
        axes=np.c_[np.full(len(b),a),np.full(len(b),a+np.pi/2),b,b+np.pi/2]
        u=np.stack([np.cos(axes),np.sin(axes)],axis=-1)
        dot=np.abs(np.einsum("nik,nk->ni",u,v))
        support=half(a-axes)+half(b[:,None]-axes)+GUARD
        thresholds.append(float(np.min(support/np.maximum(dot,1e-100),axis=1).max()))
    scale=max(thresholds)+1e-10
    assert 4*scale*np.linalg.svd(B,compute_uv=False).min()>np.sqrt(2)+GUARD
    return scale

def crop(L,B,theta,phi,emit=False):
    c,s=np.cos(phi),np.sin(phi)
    B=B@np.array([[c,s],[-s,c]])
    # 2B is a period of geometry and parity. Choose the box origin in
    # a rectangle enclosing a centered fundamental domain of 2B.
    r=np.abs(B).sum(axis=0)+1e-10
    lo,hi=-L/2-r,-L/2+r
    guard=np.linalg.norm(np.linalg.inv(B),ord=1)*(L/2+r.max())
    xs=np.arange(-int(np.ceil(guard))-1,int(np.ceil(guard))+2)
    I,J=np.meshgrid(xs,xs)
    kval=np.c_[I.ravel(),J.ravel()]
    p=kval@B
    h=half(phi+np.where(kval.sum(axis=1)%2,theta,-theta))+GUARD
    lower=p-h[:,None]
    upper=p+h[:,None]
    active=((upper>=lo)&(lower<=hi+L)).all(axis=1)
    p,h,kval,lower,upper=[x[active] for x in (p,h,kval,lower,upper)]
    a,b=lower.T
    xv=np.unique(np.r_[a[(a>=lo[0])&(a<=hi[0])],hi[0]])
    yv=np.unique(np.r_[b[(b>=lo[1])&(b<=hi[1])],hi[1]])
    xok=(a>=xv[:,None])&(upper[:,0]<=xv[:,None]+L)
    yok=(b>=yv[:,None])&(upper[:,1]<=yv[:,None]+L)
    m=xok.astype(np.int16)@yok.T
    i,j=np.unravel_index(m.argmax(),m.shape)
    if not emit:
        return int(m[i,j])
    good=xok[i]&yok[j]
    return np.c_[p[good]-[xv[i],yv[j]],phi+np.where(kval[good].sum(axis=1)%2,theta,-theta)]

def sweep(L):
    params=product(np.linspace(0,.35,14),np.linspace(0,np.pi/4,15),
                   (0.,.05,.12,.19),(0.,.07,.15),(.91,1.,1.09))
    best={"two_pose":(-1,None),"shared":(-1,None)}
    trials=0
    for theta,phi,a,b,aspect in params:
        B=np.array([[1.,-a],[b,aspect]])
        scale=pitch(B,theta)
        if scale**2*np.linalg.det(B)>1.35:
            continue
        n=crop(L,B*scale,theta,phi)
        k="two_pose" if theta else "shared"
        if n>best[k][0]:
            best[k]=(n,tuple(float(x) for x in (theta,phi,a,b,aspect,scale)))
        trials+=1
    result={}
    for k,(n,s) in best.items():
        t,f,a,b,h,l=s
        q=crop(L,l*np.array([[1.,-a],[b,h]]),t,f,True)
        v=checks(q)
        assert len(q)==n and all(z['side'] and float(z['side'])<=L for z in v.values())
        result[k]=dict(count=n,params=s,v20=v)
    return dict(L=L,trials=trials,result=result)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    B=np.eye(2)
    a=.07
    s=pitch(B,a)
    assert abs(s-(np.cos(a)+np.sin(a)))<1e-7
    U=crop(3.3,s*B,a,0.,True)
    check=checks(U)
    assert len(U)==9 and all(t['reason']=='ok' for t in check.values())
    result=[sweep(L) for L in (13.9920,14.990,17.9844)]
    p.write_text(json.dumps(dict(control_v20=check,results=result),indent=2)+'\n')

if __name__=='__main__':
    main()
