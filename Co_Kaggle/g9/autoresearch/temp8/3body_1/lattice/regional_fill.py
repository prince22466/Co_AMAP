"""Refill tilted skeletons with separate row structures on two sides of a seam."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from pilot import center
from refit import checks
from stair_fill import blocked, GAP, PITCH
from adaptive_fill import levels

def rows_in_box(ys,lo,hi,x0,x1):
    out=[]
    for y,ls,hs in zip(ys,lo,hi):
        cursor=x0
        xs=[]
        valid=(ls<=hs)&(hs>=x0)&(ls<=x1)
        for k in np.flatnonzero(valid)[np.argsort(ls[valid])]:
            if hs[k]<cursor:
                continue
            if ls[k]>cursor:
                n=1+int(np.floor((min(ls[k],x1)-cursor)/PITCH))
                xs.extend(cursor+PITCH*np.arange(n))
                cursor+=PITCH*n
            cursor=max(cursor,hs[k])
            if cursor>x1:
                break
        if cursor<=x1:
            xs.extend(cursor+PITCH*np.arange(1+int(np.floor((x1-cursor)/PITCH))))
        out.append(xs)
    idx=np.minimum(np.arange(len(ys)),np.searchsorted(ys,ys-PITCH+1e-13,side='right'))
    dp=np.zeros(len(ys)+1,dtype=int)
    take=np.zeros(len(ys),dtype=bool)
    for i,k in enumerate(idx):
        v=dp[k]+len(out[i])
        take[i]=v>dp[i]
        dp[i+1]=v if take[i] else dp[i]
    p=[]
    i=len(ys)
    while i:
        i-=1
        if take[i]:
            p.extend((x,ys[i],0.) for x in out[i])
            i=idx[i]
    assert len(p)==dp[-1]
    return np.array(p).reshape(-1,3)

def transpose(p):
    return np.c_[p[:,1],p[:,0],-p[:,2]]

def prepare(p,L,cut,swap):
    p=center(transpose(p) if swap else p,L)
    keep=np.abs(np.sin(2*p[:,2]))>cut
    q=p[keep]
    q[:,:2]=(q[:,:2]-L/2)*(1+1e-10)+L/2
    normal,_,_=levels(L,q,p[~keep])
    other,_,_=levels(L,transpose(q),transpose(p[~keep]))
    return q,normal,other

def explore(job):
    p,L,cut,swap=job
    q,ys,xs=prepare(p,L,cut,swap)
    lo,hi=blocked(q,ys)
    b=.5+GAP
    whole=rows_in_box(ys,lo,hi,b,L-b)
    best={"parallel":(-1,None,None),"crosswise":(-1,None,None)}
    cuts=[L/2+x for x in (-2.4,-1.7,-1.1,-.55,0,.55,1.1,1.7,2.4)]
    cuts=sorted(set(x for x in [*cuts, *(i+min(5e-5,(L%1)/2) for i in range(1,int(L)))] if 1.<=x<=L-1.))
    for seam in cuts:
        left=rows_in_box(ys,lo,hi,b,seam-b)
        parallel=rows_in_box(ys,lo,hi,seam+b,L-b)
        keep=xs>=seam+b
        extra=seam+b+PITCH*np.arange(int(L)+1)
        available=np.unique(np.r_[xs[keep],extra[extra<=L-b]])
        vlo,vhi=blocked(transpose(q),available)
        crosswise=transpose(rows_in_box(available,vlo,vhi,b,L-b))
        for mode,r in (("parallel",parallel),("crosswise",crosswise)):
            n=len(q)+len(left)+len(r)
            if n>best[mode][0]:
                best[mode]=(n,seam,np.r_[q,left,r])
    record=dict(n=len(p),cut=cut,swapped=swap,skeleton=len(q),whole=len(q)+len(whole),
                splits=len(cuts),parallel=best["parallel"][0],crosswise=best["crosswise"][0],
                seams={k:t[1] for k,t in best.items()})
    return record,{k:v[2] for k,v in best.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    control=np.array([(.5+i*PITCH+GAP,.5+j*PITCH+GAP,0.) for i,j in product(range(5),repeat=2)])
    control[11,2]=1e-5
    rc,pc=explore((control,5.0001,1e-6,False))
    assert rc["crosswise"]==rc["parallel"]==25, rc
    v=checks(pc["crosswise"])
    assert all(t["reason"]=="ok" for t in v.values())
    L=13.9920
    p=load(args.baseline)
    nj=[n for n in range(179,183) if n in p and side(p[n])<L]
    ans=[]
    best={mode:(-1,None,None) for mode in ("parallel","crosswise")}
    corners=list(product(nj,(.001,.03),(False,True)))
    with ProcessPoolExecutor(5) as pool:
        for record,q in pool.map(explore,[(p[n],L,t,b) for n,t,b in corners]):
            ans.append(record)
            for mode in best:
                if record[mode]>best[mode][0]:
                    best[mode]=(record[mode],record,q[mode])
    proofs={k:checks(r[2]) for k,r in best.items()}
    assert all(t['side'] and float(t['side'])<=L for p in proofs.values() for t in p.values())
    args.out.write_text(json.dumps(dict(control_v20=v,side=L,cases=ans,
                                       best={k:r[1] for k,r in best.items()},v20=proofs),indent=2)+'\n')

if __name__=='__main__':
    main()
