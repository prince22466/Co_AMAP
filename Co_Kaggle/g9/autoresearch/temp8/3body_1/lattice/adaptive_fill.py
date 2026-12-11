"""Refill selected S13 donor skeletons with independently positioned rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from pilot import center,half
from refit import checks
from stair_fill import blocked, GAP, PITCH

def row_slots(L,low,high):
    cursor,right=.5+GAP,L-.5-GAP
    xs=[]
    valid=(low<=high)&(high>=cursor)&(low<=right)
    for k in np.flatnonzero(valid)[np.argsort(low[valid])]:
        if high[k]<cursor:
            continue
        if low[k]>cursor:
            n=1+int(np.floor((min(low[k],right)-cursor)/PITCH))
            xs.extend(cursor+PITCH*np.arange(n))
            cursor+=PITCH*n
        cursor=max(cursor,high[k])
        if cursor>right:
            break
    if cursor<=right:
        xs.extend(cursor+PITCH*np.arange(1+int(np.floor((right-cursor)/PITCH))))
    return xs

def levels(L,q,dropped):
    h=.5+GAP
    y0,y1=h,L-h
    ys=y0+np.arange(int(L)+1)*PITCH
    phase=np.linspace(0,PITCH,24,endpoint=False)
    grid=ys[None,:]+phase[:,None]
    uniform=(grid>=y0)&(grid<=y1)
    events=np.r_[q[:,1]+half(q[:,2])+h,q[:,1]-half(q[:,2])-h,
                 dropped[:,1],y0,y1]
    normal=np.r_[grid[uniform],events,np.linspace(y0,y1,781)]
    normal=normal[(normal>=y0)&(normal<=y1)]
    return np.unique(normal),grid,uniform

def run(L,p,cut,swap):
    p=p.copy()
    if swap:
        p=np.c_[p[:,1],p[:,0],-p[:,2]]
    p=center(p,L)
    keep=np.abs(np.sin(2*p[:,2]))>cut
    q=p[keep]
    q[:,:2]=(q[:,:2]-L/2)*(1+1e-10)+L/2
    ys,grid,uniform=levels(L,q,p[~keep])
    a,b=blocked(q,ys)
    rows=[row_slots(L,x,y) for x,y in zip(a,b)]
    count=np.array([len(row) for row in rows])
    j=np.minimum(np.arange(len(ys)),np.searchsorted(ys,ys-PITCH+1e-13,side='right'))
    dp=np.zeros(len(ys)+1,dtype=int)
    take=np.zeros(len(ys),dtype=bool)
    for i,k in enumerate(j):
        total=dp[k]+count[i]
        take[i]=total>dp[i]
        dp[i+1]=total if take[i] else dp[i]
    chosen=[]
    k=len(ys)
    while k:
        i=k-1
        if take[i]:
            chosen.extend((x,ys[i],0.) for x in rows[i])
            k=j[i]
        else:
            k=i
    lookup=np.zeros_like(grid,dtype=int)
    lookup[uniform]=count[np.searchsorted(ys,grid[uniform])]
    witness=np.r_[q,np.array(chosen).reshape(-1,3)]
    result=dict(n=len(p),cut=cut,swapped=swap,skeleton=len(q),test_rows=len(ys),
                uniform=int(lookup.sum(axis=1).max()+len(q)),adaptive=int(dp[-1]+len(q)))
    assert len(witness)==result['adaptive'] and result['adaptive']>=result['uniform']
    return result,witness

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    side0=3.0001
    grid=np.array([(.5+i*PITCH+GAP,.5+j*PITCH+GAP,0.) for i,j in product(range(3),repeat=2)])
    grid[6,2]=1e-5
    control,q=run(side0,grid,1e-6,False)
    assert control['adaptive']==9
    v=checks(q)
    assert all(t['reason']=='ok' for t in v.values())
    L=13.9920
    p=load(args.baseline)
    nj=[n for n in range(175,183) if n in p and side(p[n])<L]
    ans=[]
    max_val,max_witness=-1,None
    max_gain,gain_witness=-1,None
    with ProcessPoolExecutor(5) as pool:
        cases=list(product(nj,(.001,.03,.10),(False,True)))
        for r,q in pool.map(run,[L]*len(cases),[p[n] for n,_,_ in cases],
                            [k for _,k,_ in cases],[swap for _,_,swap in cases]):
            ans.append(r)
            if r['adaptive']>max_val:
                max_val,best,max_witness=r['adaptive'],r,q
            gain=r['adaptive']-r['uniform']
            if gain>max_gain:
                max_gain,biggest,gain_witness=gain,r,q
    proofs=[checks(q) for q in (max_witness,gain_witness)]
    assert all(t["side"] and float(t["side"])<=L for p in proofs for t in p.values()), (best,biggest,proofs)
    args.out.write_text(json.dumps(dict(control_v20=v,side=L,cases=ans,
                                       best=best,biggest_gain=biggest,v20=proofs),indent=2)+'\n')

if __name__=='__main__':
    main()
