"""Conservative 2D bound for noninterleaving true AABBs of owned v20 modules."""
from argparse import ArgumentParser
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.common import metric_v20 as v20
from .opaque_modules import PIN, UNIT, capacity
from .projection import PIN as BASELINE_PIN

def enclosed_dims(rows,scales):
    I=v20.mpmath.iv
    with v20.working_dps(55):
        lo=[[],[]];hi=[[],[]]
        for x,y,a in rows:
            a=I.mpf(a)
            h=(abs(I.cos(a))+abs(I.sin(a)))*.5
            for j,c in enumerate((I.mpf(x),I.mpf(y))):
                lo[j].append(c-h)
                hi[j].append(c+h)
        intervals=[v20.iv_max(hi[j])-v20.iv_min(lo[j]) for j in range(2)]
        ans={}
        for d in scales:
            r=[]
            for x in intervals:
                z=(x*d).a._mpi_[0]
                r.append(int(v20.mpmath.libmp.to_int(z,'f')))
            ans[d]=tuple(r)
        return ans

def scaled_sqrt(a,b):
    # ceil(sqrt(a / b)*UNIT) exactly using a single integer radicand test.
    target=a*UNIT**2
    r=math.isqrt(target//b)
    return r+int(r*r*b<target)

def solve(rects,w,s,strict):
    C=capacity(w,s,strict)
    items={s:(UNIT,1,s)}
    for n,a,b in rects:
        if max(a,b)>C:continue
        for x,y in ((a,b),(b,a)):
            if x<1 or y<1:raise AssertionError((n,x,y))
            k=scaled_sqrt(n*x,y)
            if x not in items or k>items[x][0]:
                items[x]=(k,n,y)
    # Discard one-dimensional dominated widths; both orientations were allowed.
    items=[(x,*z) for x,z in sorted(items.items())]
    frontier=[]
    for p in items:
        if not frontier or p[1]>frontier[-1][1]:frontier.append(p)
    D=np.zeros(C+1,dtype='int64')
    path=[D]
    for width,val,*_ in frontier:
        full,tail=divmod(C+1,width)
        j=np.arange(full+bool(tail))[:,None]*val
        p=np.full((len(j),width),-10**13,dtype='int64')
        p.ravel()[:C+1]=D
        D=(np.maximum.accumulate(p-j,axis=0)+j).ravel()[:C+1].copy()
        path.append(D)
    high=int(D[C])
    if s<=1000:
        ref=[0]*(C+1)
        for t in range(1,C+1):
            ref[t]=max((p+ref[t-x] for x,p,*_ in frontier if x<=t),default=0)
        assert ref[-1]==high
    used=[];k=C
    for i in reversed(range(len(frontier))):
        x,val,n,y=frontier[i];q=0
        while k>=x and path[i+1][k]==val+path[i+1][k-x]:
            q+=1; k-=x
        if q:used.append(dict(n=n,copies=q,x_lower_units=x,y_lower_units=y,weight_upper=val))
        assert path[i+1][k]==path[i][k]
    assert sum(z['copies']*z['weight_upper'] for z in used)==high
    return dict(width=str(w),strict_width=strict,scale=s,count_upper=high**2//UNIT**2,
                profits_upper=high,bank_dims=len(rects),nondominated_axis_items=len(frontier),
                independent_recurrence=s<=1000,maximizing_relaxed_chain=used)

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('coordinates',type=Path);a.add_argument('lengths',type=Path)
    z=a.parse_args()
    assert hashlib.sha256(z.coordinates.read_bytes()).hexdigest()==BASELINE_PIN
    assert hashlib.sha256(z.lengths.read_bytes()).hexdigest()==PIN
    S=(100,1000,10000)
    out={s:[] for s in S}
    with z.lengths.open() as f:
        accepted={int(r['n']) for r in csv.DictReader(f) if Decimal(r['L'])>0}
    for n,rows in groups(z.coordinates):
        if n>323:break # n >= 324 excluded by area alone
        if n not in accepted:continue
        for s,(x,y) in enclosed_dims(rows,S).items():
            out[s].append((n,x,y))
    print(json.dumps(dict(baseline_sha256=BASELINE_PIN,sides_sha256=PIN,results=[
        solve(out[s],w,s,strict) for w,strict in ((Decimal(18),True),(Decimal('17.9844'),False)) for s in S]),indent=2))
if __name__=='__main__':main()
