"""Vectorized exhaustive continuous alpha assignment extrema for a fixed frame."""
from itertools import product
import math
import numpy as np
from autoresearch.temp8.dotty_1.n115_material_transport.transport import wrap

ASSIGN=list(product((0,1),repeat=6))
def batch(P,T,F,S,A,delta,angle,regimes):
    # Each candidate box for a shifted tile is 1+2*delta wide and
    # 2*delta high. With true unit inscribed disk radii .5, at most
    # two source centers fit in that rectangle in this guard.
    k=len(F)
    I,U,V,TH,SP,FC,FA,old=(np.array(q)for q in zip(*F))
    W=P[I,:2];J=S-A
    C=W[:,None,:]+SP[:,None,None]*(J[None,:,0,None]*U[:,None,:]+J[None,:,1,None]*V[:,None,:])
    L=C+.5*SP[:,None,None]*U[:,None,:]
    d,hit=T.query(L.reshape((-1,2)),k= min(6,len(P)))
    hit=hit.reshape((k,6,-1))
    R=(P[hit,:2]-C[:,:,None,:])/SP[:,None,None,None]
    x=np.einsum('ijkl,il->ijk',R,U)
    y=abs(np.einsum('ijkl,il->ijk',R,V))
    a=abs(wrap(P[hit,2]-TH[:,None,None]))
    ok=(y<=delta)&(a<=angle)&(x>=-delta)&(x<=1.+delta)
    assert np.max(ok.sum(axis=2),initial=0)<=2
    j=np.argsort(~ok,axis=2,kind='stable')[:,:,:2]
    Z=j
    def take(z):return np.take_along_axis(z,Z,axis=2)
    X,Y,ANG,ID,OK=map(take,(x,y,a,hit,ok))
    good=OK.any(axis=2).all(axis=1)
    if not good.any():return 0,{m:[] for m in regimes}
    indices=np.flatnonzero(good)
    X,Y,ANG,ID,OK=[v[good]for v in (X,Y,ANG,ID,OK)]
    SP,FC,FA=[v[good]for v in (SP,FC,FA)]
    n=len(X);fo=np.arange(6)
    best={name:dict(err=np.full(n,np.inf),a=np.full(n,np.inf),data=[None]*n)for name in regimes}
    # Hold best in raw numeric arrays, never call a fit. For a fixed
    # matching, max(|alpha-x_i|) is minimized by clipped extreme midpoint.
    for assign in ASSIGN:
        take0=np.asarray(assign)
        valid=OK[:,fo,take0].all(axis=1)
        if not valid.any():continue
        mu=X[:,fo,take0]
        vv=Y[:,fo,take0].max(axis=1);mi,ma=mu.min(1),mu.max(1);m=.5*(mi+ma)
        aa=np.maximum(FA,ANG[:,fo,take0].max(axis=1));oid=ID[:,fo,take0]
        for name,(lo,hi,internal,strict,pad)in regimes.items():
            B=best[name]
            t=np.clip(m,lo,hi)
            rem=np.maximum(vv,np.maximum(t-mi,ma-t))
            e=np.maximum(FC,rem)*SP
            g=valid&(e<=delta)&((e<B['err']-1e-14)|((abs(e-B['err'])<=1e-14)&(aa<B['a'])))
            if internal is not None:g&=(mu[:,0]>internal)&(mu[:,0]<1.-internal)
            if strict is not None:g&=(e<=strict[0])&(aa<=strict[1])&(SP>=pad[0])&(SP<=pad[1])
            ix=np.flatnonzero(g)
            for i in ix:
                B['data'][i]=dict(alpha=float(t[i]),max_center_component_residual=float(e[i]),
                    max_shifted_center_component_residual=float(rem[i]*SP[i]),max_fixed_center_component_residual=float(FC[i]*SP[i]),
                    max_bearing_mismatch=float(aa[i]),old_shifted_ids=oid[i].astype(int).tolist(),
                    actual_shifted_post_alpha=float(mu[i,0]),all_measured_alpha=mu[i].tolist())
            B['err'][g]=e[g];B['a'][g]=aa[g]
    return int(good.sum()),{name:[(int(indices[k]),z)for k,z in enumerate(B['data'])if z is not None]for name,B in best.items()}
