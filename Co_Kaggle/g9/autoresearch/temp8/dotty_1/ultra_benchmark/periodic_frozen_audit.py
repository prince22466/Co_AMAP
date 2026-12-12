"""Exact finite cut-mask audit of the frozen pre-cut fractional cells (no new search)."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.ultra_benchmark.periodic_open import DLL,BEFORE,AFTER,PRE_CAP,basis,stage,N
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import seed
PAD=1e-8
C=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
def shifts(p,B):
    a=p[:,2]
    u=np.c_[np.cos(a),np.sin(a)]
    v=np.c_[-u[:,1],u[:,0]]
    return ((C[None,:,:1]*u[:,None,:]+C[None,:,1:]*v[:,None,:])@np.linalg.inv(B).T)
def events(c,r):
    ends=np.unique(np.r_[0.,1.,(c-r-PAD)%1.,(c+r+PAD)%1.])
    masks={}
    for l,h in zip(ends[:-1],ends[1:]):
        x=(l+h)*.5
        if not (l<x<h):continue
        flags=abs((x-c+.5)%1.-.5)<=r+PAD
        val=sum((1<<i)for i in np.flatnonzero(flags).tolist())
        masks.setdefault(val,float(x))
    return masks
def frozen(p,B,selected):
    z=shifts(p,B);r=np.max(abs(z),axis=1)
    c=p[:,:2]%1.
    X,Y=(events(c[:,i],r[:,i]) for i in (0,1))
    value,mask,x,y=min(((u|v).bit_count(),u|v,a,b)for u,a in X.items()for v,b in Y.items())
    # Independent corner projection at the proposed optimum.
    v=((c-np.array([x,y]))%1.)[:,None,:]+z
    true=np.any((v<=PAD)|(v>=1.-PAD),axis=(1,2))
    chk=sum(1<<int(i)for i in np.flatnonzero(true))
    assert chk==mask
    i,j=min(X,key=int.bit_count),min(Y,key=int.bit_count)
    result=dict(minimum_joint=value,independent=(i|j).bit_count(),origin=[x,y],arrangements=[len(X),len(Y)],
                crossing_indices=[i for i in range(len(p))if mask>>i&1],heuristic=[])
    for o in selected:
        if o is None:continue
        W=((c-np.array(o))%1.)[:,None,:]+z
        flag=np.any((W<=PAD)|(W>=1.-PAD),axis=(1,2))
        result['heuristic'].append(int(flag.sum()))
    return result
def trial(xx):
    rec,cp=xx;d=DLL(cp)
    t,arm=rec['t'],rec['arm']
    q=seed(N,t+1000);q[:,:2]/=3.920
    rr,ss=rec['source_shape']
    for i,(L,cap,k)in enumerate(zip(BEFORE,PRE_CAP,(1.,.78),strict=True)):
        q,n=stage(d,q,basis(L,rr*k,ss*k),L,1. if arm=='periodic'else 0.,cap)
        assert abs(n['value']-rec['pre'][i]['value'])<1e-12
    a=frozen(q,basis(AFTER[0],rr*.60,ss*.60),[z['cut']for z in rec['choices']])
    return dict(t=t,arm=arm,**a)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);z=a.parse_args()
    o=z.run.resolve();b=(o/'receipt.json').read_bytes();r=json.loads(b);assert len(r['runs'])==64
    U=dict(receipt_sha256=hashlib.sha256(b).hexdigest(),
           method='independent arrangement of guarded fractional intervals, using inverse cell basis on actual vertices',
           scope='fixed terminal pre-cut positions, not post-movement packing bound',runs=[])
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record in pool.map(trial,[(k,o/'periodic_open.so')for k in r['runs']]):U['runs'].append(record)
    (o/'frozen_cut_audit.json').write_text(json.dumps(U,indent=2)+'\n')
if __name__=='__main__':main()
