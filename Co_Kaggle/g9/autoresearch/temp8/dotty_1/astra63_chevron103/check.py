"""One prescribed mixed chevron at n103. No free packing optimizer."""
import sys,json,hashlib
from pathlib import Path
from decimal import Decimal as D
from ..ultra_58_phasehub.core import audit_control
from ..ultra_318.strike import V20
from ..astra63_fold103.geometry import shape,verts,intra
import numpy as np
W=10.6742320
P=shape(W,True)
def ids():
    Q=P.copy()
    Z=np.zeros((len(Q),2));Z[:]=Q[:,:2]-W/2
    forms=Z.sum(1)
    oid=np.flatnonzero((abs(abs(forms)-3.5*np.sqrt(2))<1e-4)&(Q[:,2]>.5))
    aid=np.flatnonzero((abs(abs(forms)-(W-4))<1e-4)&(Q[:,2]<.1))
    return oid, aid
O,B=ids()
normal=np.array([1.,1.])/np.sqrt(2.)
tangent=np.array([-1.,1.])/np.sqrt(2.)
def block(angle=.5,post=.08,dx=.0055,step=1.011):
    Q=P.copy()
    for i in O:
        sign=np.sign((P[i,:2]-W/2)@normal); j=int(round((P[i,:2]-W/2)@tangent))
        Q[i,:2]=W/2+sign*(3.5+dx)*normal+j*step*tangent
        Q[i,2]+=np.deg2rad(angle)*(-1.)**j
    t=np.deg2rad(post)
    z=(np.cos(t)+np.sin(t)-1)/2+1.e-6
    for i in B:
        sign=np.sign((P[i,:2]-W/2)@normal)
        Q[i,:2]-=sign*z
        j=int(np.floor(min(P[i,0],W-P[i,0])))
        Q[i,2]=(-1.)**j*t
    return Q

def path_check(P,Q,m=128):
    p,q=np.triu_indices(len(P),1)
    def support(t):
        R=P+t*(Q-P)
        u=R[:,:2]
        a=R[:,2]; d=u[q]-u[p]
        n=np.stack((a[p],a[q],a[p]+np.pi/2,a[q]+np.pi/2),axis=1)
        L=d[:,0,None]*np.cos(n)+d[:,1,None]*np.sin(n)
        ang=a[p]-a[q]
        sep=np.c_[L,-L]-.5*(1+abs(np.sin(ang))+abs(np.cos(ang)))[:,None]
        h=(abs(np.sin(a))+abs(np.cos(a)))/2
        wall=np.min(np.minimum(u,W-u)-h[:,None])
        return sep,float(wall)
    first,wall=support(0.)
    gap=1.
    for j in range(1,m+1):
        next_,w=support(j/m)
        wall=min(wall,w)
        gap=min(gap,float(np.max(np.minimum(first,next_),axis=1).min()))
        first=next_
    delta=np.linalg.norm(Q[:,:2]-P[:,:2],axis=1).max()
    omega=abs(Q[:,2]-P[:,2]).max()
    assert delta<.034 and omega<.009 and W*np.sqrt(2)<16
    eps=.003/(8*m*m)+1.e-10
    assert min(gap,wall)>eps
    return dict(steps=m,min_common_gap=gap,wall=wall,error=eps,path_separation=gap-eps,path_wall=wall-eps)

def disk_guard(X):
    # Integer cover of [0.5,W−0.5]^2. The tree only suggests one blocker per cell.
    from scipy.spatial import cKDTree
    from math import isqrt
    scale=10**8
    Z=np.rint(X[:,:2]*scale).astype(np.int64)
    k=512;w=int(D(str(W))*scale)
    edge=scale//2+np.arange(k+1,dtype=np.int64)*(w-scale)//k
    x=(edge[1:]+edge[:-1])//2
    pts=np.stack(np.meshgrid(x,x),axis=2).reshape(-1,2)
    I=cKDTree(Z).query(pts,workers=1)[1]
    E=abs(pts-Z[I])+((w-scale+2*k-1)//(2*k))+2
    r2=int((E[:,0]**2+E[:,1]**2).max())
    bound=(isqrt(r2)+1)/scale
    assert (isqrt(r2)+1)**2>r2 and bound+.034+.08<1
    return dict(cells=k*k,scale=scale,r2=r2,nearest=bound,
                entire_path=bound+.034,additional_independent_motion=.08)

def rank():
    # Nominal seats may each shift .002 along each axis and rotate .1 degrees.
    e=D('.006')
    pi=D('3.141593')
    assert D('.004')+pi/1800<e
    z=D('.9828')
    assert z*(1+pi/180)<1
    lower=D('1.414213')
    assert lower**2<2
    rows=[]
    for w in [D(str(W)),D('10.679232047362')]:
        a=(w-4+2*e)/lower-z
        b=w/lower-z
        gap=21*z-2*(a+b)
        assert a/4<z and gap>0
        rows.append(dict(width_upper=str(w),proxy=str(z),A_upper=str(a),
                         B_upper=str(b),contradiction_margin_lower=str(gap)))
    return dict(epsilon=str(e),width_threshold_lower=str(2-e+25*z*lower/4),checks=rows)

def main(root):
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    Q=block()
    active=np.r_[O,B]
    old={70,78,16,18,15,62,86,69,77,71,63,26,28,25,79,55,72,64}
    assert not old.intersection(active) and len(active)==22
    assert set(active)==set(np.flatnonzero(np.max(abs(Q-P),axis=1)>1.e-9))
    nominal=np.array([[i+.5,j+.5] for i in range(4) for j in range(4-i)])
    nominal=np.concatenate([W/2+(nominal-W/2)*r for r in ((1,1),(1,-1),(-1,1),(-1,-1))])
    assert np.max(abs(Q[:40,:2]-nominal))<=.002 and np.max(abs(Q[:40,2]))<=np.deg2rad(.1)
    assert np.max(abs(Q[40:,2]-np.pi/4))<np.deg2rad(1.)
    data=dict(v20=V20,target=W,outer_layers=O.tolist(),corner_posts=B.tolist(),
              roles_disjoint_from_old=True,path=path_check(P,Q),disk=disk_guard(P),rank=rank(),arms={})
    for name,X in [('unchanged',P),('chevron',Q)]:
        row=audit_control(root/name,X,W)
        assert row['n']==102 and row['side']<W
        row['all_pairs']=len(P)*(len(P)-1)//2
        data['arms'][name]=row
        print(name,row['n'],row['side'],intra(X))
    print(data['disk'],data['rank'],data['path'])
    (root/'receipt.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
