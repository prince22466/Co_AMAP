"""Asymmetric perpendicular tilted bands with an axis-parallel core."""
import argparse
import json
from pathlib import Path
import numpy as np
from refit import checks

P=1.+1e-8
G=3e-8

def dimension(m,t):
    return 0. if m==0 else P*(m-1)*np.cos(t)+np.cos(t)+np.sin(t)+2*G

def strip(m,t,W,emit=False):
    if not m:
        return np.empty((0,3)) if emit else 0
    c,s=np.cos(t),np.sin(t)
    h=(c+s)/2+G
    p=P/c
    a=(W-2*h)/p
    if a<0:
        return np.empty((0,3)) if emit else 0
    offsets=s*P/p*np.arange(m)
    events=np.r_[0.,(-offsets)%1,(a-offsets)%1]
    eps=2e-12
    phases=np.r_[events,(events-eps)%1,(events+eps)%1]
    r=(offsets[None,:]+phases[:,None])%1
    counts=np.maximum(0,1+np.floor(a-r+1e-13)).astype(int)
    i=int(counts.sum(axis=1).argmax())
    if not emit:
        return int(counts[i].sum())
    return np.array([(h+p*(r[i,j]+k),h+j*P*c,-t) for j in range(m)
                     for k in range(counts[i,j])]).reshape(-1,3)

def grid_count(W):
    return max(0,int(np.floor((W-2*G)/P)))

def examine(L,specs,locked=False):
    options=sorted((dimension(m,t),m,t) for m,t in specs if dimension(m,t)<L)
    top=-1
    frontier=[]
    for w,m,t in options:
        c=strip(m,t,L)
        if c<=top:
            continue
        frontier.append((w,m,t,c))
        top=c
    use=frontier if not locked else [(w,m,t,strip(m,t,L)) for w,m,t in options]
    best=(-1,None)
    pairs=0
    for v,mv,tv,nv in use:
        W=L-v
        nx=grid_count(W)
        for h,mh,th in options:
            if locked and (mh!=mv or th!=tv):
                continue
            c=nv+strip(mh,th,W)+nx*grid_count(L-h)
            pairs+=1
            if c>best[0]:
                best=c,(mv,tv,mh,th)
    return best,pairs,len(frontier)

def construct(L,spec):
    mv,tv,mh,th=spec
    v,h=dimension(mv,tv),dimension(mh,th)
    q=strip(mv,tv,L,True)
    q=np.c_[L-q[:,1],q[:,0],q[:,2]+np.pi/2]
    r=strip(mh,th,L-v,True)
    grid=np.array([(.5+G+i*P,.5+G+h+j*P,0.) for i in range(grid_count(L-v))
                   for j in range(grid_count(L-h))]).reshape(-1,3)
    return np.vstack([q,r,grid])

def proof(L,spec,n):
    p=construct(L,spec)
    assert len(p)==n
    v=checks(p)
    assert all(t['side'] is not None and float(t['side'])<=L for t in v.values())
    return v

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    # Rebuild a published scale control from its published parameters,
    # not from a coordinate file or imported executable.
    A=(16,2*np.arctan(3/41),8,2*np.arctan(7/51))
    ctrl=proof(49.9752,A,2458)
    report=[]
    for L,ref in ((15.96288,236),(15.9828358,236),(17.9844,302)):
        specs=[(0,0.)]+[(m,float(t)) for m in range(1,int(L)+2)
                        for t in np.linspace(0,np.pi/4,145)]
        a,scans,keep=examine(L,specs)
        b,k,_=examine(L,specs,True)
        count,spec=a
        report.append(dict(side=L,count=count,opts=spec,pareto_options=keep,pairs=scans,
                           locked_count=b[0],locked_pairs=k,straight_bound=ref,
                           v20=proof(L,spec,count)))
    p.write_text(json.dumps(dict(control=ctrl,report=report),indent=2)+'\n')

if __name__=='__main__':
    main()
