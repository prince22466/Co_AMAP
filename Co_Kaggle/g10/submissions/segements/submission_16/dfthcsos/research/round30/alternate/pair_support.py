"""Integer support witness for asymmetric FeMoCo tree angles, independent of coefficient fitting."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from asym_precision import BITS,N,S14_PIN,sha

def tree_support(words,edges,bits):
    """Exact nonzero patterns: no addition/cancellation in this tree chart."""
    assert tuple(sorted(edges[:,1]))==tuple(range(1,len(edges)+1))
    v=np.zeros((len(words),len(edges)+1),dtype=bool)
    v[:,0]=True
    mod=1<<(bits-1)
    for k,(p,c) in enumerate(edges):
        assert not v[:,c].any()
        x=v[:,p].copy()
        a=words[:,k]
        v[:,p]=x&((a+(mod//2))%mod!=0)
        v[:,c]=x&(a%mod!=0)
    return v

def admissible_pairs(precision,edges):
    """Reachable pair in a single ray using any words at this edge-bit schedule."""
    n=len(precision)+1
    a=np.zeros((n,n),dtype=bool);a[0,0]=True
    for q,(p,c) in zip(precision,edges,strict=True):
        assert not a[c].any()
        if q<=1 or not a[p,p]:continue
        parent=a[p].copy()
        a[c]=parent
        a[:,c]=parent
        a[c,c]=True
        a[p,c]=a[c,p]=q>=3
    return a

def omitted(T,mask):
    return float(np.sqrt(np.sum(np.square(T[~mask]))))

def evaluate(T,pair,u_edges,words,levels,shape):
    R,B,C=shape
    physical=tree_support(words,u_edges,BITS)
    co=physical[:,pair.i]&physical[:,pair.j]
    a=co.any(axis=0)
    grouped=np.zeros_like(T,dtype=bool)
    unique=[]
    for group in co.reshape(R,B,-1):
        ids=np.flatnonzero(group.any(axis=0))
        grouped[np.ix_(ids,ids)]=True
        unique.append(len(ids))
    report=dict(actual_full_support_floor_Ha=omitted(T,a[:,None]&a[None,:]),
                actual_group_support_floor_Ha=omitted(T,grouped),
                represented_pair_coordinates=int(a.sum()),coord_support_by_group=unique,
                per_ray_support_histogram=np.bincount(physical.sum(axis=1)).tolist())
    if levels is not None:
        cap=admissible_pairs(levels,u_edges)[pair.i,pair.j]
        assert np.all(cap[a])
        report.update(all_legal_chart_pair_capacity=int(cap.sum()),
                      all_legal_chart_floor_Ha=omitted(T,cap[:,None]&cap[None,:]),
                      effective_precision_hist=np.bincount(levels).tolist())
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('numeric',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    assert sha(a.s14)==S14_PIN
    rec=json.loads((a.numeric/'receipt.json').read_text())
    target,pair,_=read_target(a.s14)
    out={}
    for item in rec['results']:
        mode=item['arm']
        d=np.load(a.numeric/(mode+'.npz'))
        edges=d['tree_edges'];sh=d['w'].shape
        assert item['chart_sha256']==sha(a.numeric/(mode+'.npz'))
        q=None
        if mode in ('q2','q3','q4','q5'):
            q=np.full(N-1,int(mode[1:]),dtype=int)
        if mode in ('adaptive','gain'):
            q=np.ones(N-1,dtype=int)
            for x in item['trace']['changes']:
                q[x['edge']]=x['q']
        out[mode]=evaluate(target,pair,edges,d['actual'][N:],q,sh)
        print(mode,out[mode],flush=True)
    a.out.write_text(json.dumps(dict(s14_sha256=S14_PIN,results=out),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
