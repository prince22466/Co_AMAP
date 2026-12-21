"""Small-angle shared tangent programs scored by their actual packed FeMoCo span."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,qr
from dfthcsos.verify import load_inputs
from quantized_pursuit import read_target
from affine_dense_bank import (BITS,SHAPE,S14_PIN,TEACHER_PIN,counts,decode,dense_inputs,
    real_onebody,sha,span_bound,LAM_FLOOR)
from affine_offset_oracle import price
from piecewise_affine_bank import centers_for

def actual_mode_span(words,edges,pair,weighted_modes):
    F=pair.feature(decode(words,edges))
    Q,R,_=qr(F.T,mode='economic',pivoting=True,check_finite=False)
    d=np.abs(np.diag(R))
    rank=int(np.count_nonzero(d>max(1.e-13,1.e-10*d[0])))
    X=Q[:,:rank].T@weighted_modes
    mat=X.T@X
    return float(np.vdot(mat,mat)),rank

def masks(anchors,edges,pair,wm):
    scales=[]
    base=anchors[:SHAPE[0]]
    F=pair.feature(decode(base,edges))
    Q=qr(F.T,mode='economic',check_finite=False)[0]
    N=base.shape[1]
    strength=np.zeros(N,float)
    for k in range(N):
        you=base.copy()
        you[:,k]^=1
        Y=pair.feature(decode(you,edges))
        D=Y-(Y@Q)@Q.T
        strength[k]=np.square(D@wm).sum()/max(1.e-15,np.square(D).sum())
    order=np.argsort(-strength,kind='stable')
    rng=np.random.default_rng(301366)
    for k in range(10):scales.append(order[k::10][:6])
    for n in (4,8,12,16):
        for j in range(9):
            p=np.maximum(strength,1.e-14)**.60
            ix=rng.choice(N,n,p=p/p.sum(),replace=False)
            scales.append(ix)
    m=np.zeros((len(scales),N),dtype=np.int64)
    for j,k in enumerate(scales):m[j,k]=1
    k=np.unique(m,axis=0,return_index=True)[1]
    return m[np.sort(k)],strength

def search(anchors,pool,edges,pair,wm,args):
    rng=np.random.default_rng(301031)
    generators=[]
    trace=[]
    from affine_dense_bank import grow_cube
    for stage in range(5):
        S=grow_cube(np.zeros_like(anchors[0]),generators)
        ss={x.tobytes() for x in S}
        ix=[i for i in range(len(pool)) if pool[i].tobytes() not in ss]
        heads=ix[:3]
        tail=ix[3:]
        if tail:heads+=rng.choice(tail,min(args.offers-3,len(tail)),replace=False).tolist()
        seen=[]
        for i in heads:
            ww,ids=centers_for([*generators,pool[i]],anchors)
            score,k=actual_mode_span(ww,edges,pair,wm)
            seen.append((score,k,i,ids))
        best=max(seen,key=lambda k:k[0])
        score,k,i,j=best
        generators.append(pool[i])
        trace.append(dict(step=stage+1,proposed_indices=heads,picked=int(i),mode_capture=score,
                          numerical_rank=k,angles=np.flatnonzero(pool[i]).tolist(),centers=j,
                          assigned_scores=[(float(s),int(r),int(l)) for s,r,l,_ in seen]))
        print('low bit span search',stage+1,score,k,flush=True)
    words,chosen=centers_for(generators,anchors)
    return words,trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('teacher',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--offers',type=int,default=5)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.s14)==S14_PIN and sha(a.teacher)==TEACHER_PIN
    H,pair,_=read_target(a.s14)
    orig=load_inputs(a.s14)
    d=dict(np.load(a.teacher,allow_pickle=False));edges=d['tree_edges']
    ny=len(H);vals,V=eigh(H,subset_by_index=(ny-36,ny-1),check_finite=False)
    _,bank,info=dense_inputs(H,pair,d,edges,V,vals)
    wm=V*np.sqrt(np.maximum(vals,0.))[None,:]
    pool,d1=masks(bank,edges,pair,wm)
    words,tr=search(bank,pool,edges,pair,wm,a)
    u=decode(words,edges)
    bound=span_bound(H,pair.feature(u),SHAPE[0]*SHAPE[2])
    arc=dict(u=u.reshape(*SHAPE[:2],pair.n),w=np.zeros(SHAPE),bits=np.array(BITS),
             actual=np.concatenate((real_onebody(orig,edges),words)),tree_edges=edges,
             H1_I=orig.params['H1_I'],Hsym_lower=orig.params['Hsym_lower'])
    f=a.out/'resource-skeleton.npz'
    np.savez_compressed(f,**arc)
    exact_price=price(arc,5)
    rec=dict(scope=__doc__,s14_sha256=S14_PIN,teacher_sha256=TEACHER_PIN,
             shape=SHAPE,bits=BITS,teacher_info=info,probe_stage=tr,coefficients_fit=False,
             counts=counts(words,u),certificate=bound,resource_skeleton_sha256=sha(f),
             exact_price_census=exact_price[0],exact_price_layouts=len(exact_price),
             resource_pass_at_floor=exact_price[0]['lambda_cap_final']>=LAM_FLOOR,
             resource_pass_at_lambda52=exact_price[0]['lambda_cap_final']>=52.)
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print('low bit tangent result',bound,exact_price[0],flush=True)

if __name__=='__main__':main()
