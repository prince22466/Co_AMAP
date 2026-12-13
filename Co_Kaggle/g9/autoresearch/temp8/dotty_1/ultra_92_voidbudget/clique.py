"""Optimistic graph of coarse allowed center boxes with exact finite clique decision."""
from collections import defaultdict
import numpy as np
U=1_000_000

def cells(pts,g,phase=(0,0)):
    if g==1:return np.c_[pts,pts+1]
    aa,bb=phase
    lookup={}
    for x,y in pts.tolist():
        m=((x+aa)//g,(y+bb)//g)
        r=lookup.get(m,None)
        if r is None:lookup[m]=[x,y,x+1,y+1]
        else:
            r[0]=min(r[0],x);r[1]=min(r[1],y)
            r[2]=max(r[2],x+1);r[3]=max(r[3],y+1)
    return np.asarray(list(lookup.values()),dtype=np.int64)

def adjacencies(Q,step):
    lo,hi=Q[:,:2],Q[:,2:]
    assert ((hi-lo)**2).sum(1).max()*step*step<U*U
    v=np.maximum(hi[:,None,:]-lo[None,:,:],hi[None,:,:]-lo[:,None,:])
    # Square bounds are exact integers: difference of coordinates ≤10000000.
    occ=(v*v).sum(2)*step*step>=U*U
    np.fill_diagonal(occ,False)
    p=np.packbits(occ,axis=1,bitorder="little")
    return [int.from_bytes(a.tobytes(),'little') for a in p]

def check(G,K,nlimit):
    n=len(G);steps=0;limit=False
    def search(P,path):
        nonlocal steps,limit
        if P.bit_count()+len(path)<K:return None
        if len(path)==K:return path
        steps+=1
        if steps>nlimit:limit=True;return None
        bitvals=[];colors=[];cnt=0;vis=P
        while vis:
            cnt+=1;todo=vis
            while todo:
                b=todo&-todo
                i=b.bit_length()-1
                vis^=b
                todo&=~(G[i]|b)
                bitvals.append(b);colors.append(cnt)
        for b,c in zip(bitvals[::-1],colors[::-1]):
            if c+len(path)<K:break
            i=b.bit_length()-1
            r=search(P&G[i],path+[i])
            if r is not None:return r
            if limit:return None
            P^=b
        return None
    r=search((1<<n)-1,[])
    return r,steps,limit

def cap(pts,step,count,nlimit=4000):
    if pts is None:return dict(closed=True,reason='no centers',records=[])
    records=[]
    for g,phs in ((4,(0,0)),(2,(0,0)),(1,(0,0))):
        Q=cells(pts,g,phs)
        G=adjacencies(Q,step)
        lead,S,hit=check(G,count,nlimit)
        item=dict(coarse=g,phase=phs,vertices=len(G),nodes=S,budget_hit=hit)
        if lead is not None:item['optimistic_clique_cells']=Q[lead,:].tolist()
        records.append(item)
        if lead is None and not hit:return dict(closed=True,reason='strict disk clique',records=records)
    return dict(closed=False,reason='relaxed clique or search limit',records=records)


def smarter(G,K,nlimit):
    pool=(1<<len(G))-1
    while pool:
        prev=pool
        for bit in (1<<i for i in range(len(G)) if pool>>i&1):
            if (pool&G[bit.bit_length()-1]).bit_count()<K-1:pool&=~bit
        if prev==pool:break
    if pool.bit_count()<K:return None,1,False
    members={}
    for i in range(len(G)):
        if pool>>i&1:members.setdefault(G[i]&pool,i)
    Q=list(members.values())
    if len(Q)<K:return None,1,False
    accum=0
    Q0=Q
    for signed in (1,-1):
        ordered=sorted(Q0,key=lambda j:(-(G[j]&pool).bit_count(),signed*j))
        old=[1<<i for i in ordered]
        fresh=[1<<k for k in range(len(old))]
        H=[sum(q for x,q in zip(old,fresh) if G[j]&x) for j in ordered]
        r,st,hit=check(H,K,nlimit)
        accum+=st
        if not hit:return [ordered[j] for j in r] if r else None,accum,False
    r,st,hit=check(G,K,nlimit)
    return r,accum+st,hit
