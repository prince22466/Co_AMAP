"""Independent rational macro-area and mandatory-release checks for void-budget receipts."""
from pathlib import Path
from fractions import Fraction as F
import argparse, itertools, json, math, random, subprocess
import numpy as np
from .tri import baseread
from .clique import check, smarter
from .voidbudget import U, Q, DON, add4, sha, PIN, V20, row9

def shape(row):
    x,y,t=row
    X=F(Q*Q-t*t,Q*Q+t*t);Y=F(2*Q*t,Q*Q+t*t)
    return [(F(x)+F(DON*i,2)*X-F(DON*j,2)*Y,
             F(y)+F(DON*i,2)*Y+F(DON*j,2)*X)
            for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]

def cross(p,q,r):
    return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])

def cyclic(v):return zip(v,v[1:]+v[:1])

def intersection_area(poly,rect):
    x0,x1,y0,y1=rect
    pieces=set(p for p in poly if x0<=p[0]<=x1 and y0<=p[1]<=y1)
    for q in itertools.product((x0,x1),(y0,y1)):
        if all(cross(x,y,q)>=0 for x,y in cyclic(poly)): pieces.add(q)
    for a,b in cyclic(poly):
        for axis,ends in enumerate(((x0,x1),(y0,y1))):
            if a[axis]==b[axis]:continue
            for c in ends:
                t=(c-a[axis])/(b[axis]-a[axis])
                if not 0<=t<=1:continue
                q=tuple(x+t*(y-x) for x,y in zip(a,b))
                if x0<=q[0]<=x1 and y0<=q[1]<=y1:pieces.add(q)
    points=sorted(pieces)
    if len(points)<3:return F(0)
    def half(pts):
        ans=[]
        for i in pts:
            while len(ans)>=2 and cross(*ans[-2:],i)<=0:ans.pop()
            ans.append(i)
        return ans[:-1]
    hull=half(points)+half(points[::-1])
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in cyclic(hull)))/2


def no_inner_overlap(shapes):
    local=0
    for A,B in itertools.combinations(shapes,2):
        if any(max(p[j] for p in A)<=min(p[j] for p in B) or
               max(p[j] for p in B)<=min(p[j] for p in A) for j in (0,1)):continue
        local+=1
        for P in (A,B):
            for x,y in list(cyclic(P))[:2]:
                d=(x[1]-y[1],y[0]-x[0])
                pa=[sum(k*t for k,t in zip(u,d)) for u in A]
                pb=[sum(k*t for k,t in zip(u,d)) for u in B]
                if max(pa)<=min(pb) or max(pb)<=min(pa):break
            else:continue
            break
        else:raise AssertionError(('inner material overlap',A,B))
    return local

def area_case(case,atlas):
    h,P,A=baseread(atlas)
    n,m,K,G,N,detail,step,origin,lo,hi=h
    assert -415000<=A[0][0]<A[-1][0]<=415000
    shapes=[shape(x) for x in P]
    xcut=[math.ceil(F(k*G,4)) for k in range(5)]
    def panel(i):
        return max(lo,origin+step*xcut[i]),min(hi,origin+step*xcut[i+1])
    V={}
    for i,j in itertools.product(range(4),repeat=2):
        x0,x1=panel(i);y0,y1=panel(j)
        free=((x1-x0)*(y1-y0)-sum(intersection_area(p,(x0,x1,y0,y1)) for p in shapes))/(U*U)
        declared=F(str(case['geometry']['spatial_gap_area'].get(str((i,j)),0)))
        slack=declared-free
        assert F(0)<=slack<=F((xcut[i+1]-xcut[i])*(xcut[j+1]-xcut[j]),10**8),(n,i,j,float(slack))
        V[str((i,j))]=dict(exact_inner_void=float(free),outward_rounding=float(slack))
    raw=((hi-lo)**2-sum(intersection_area(p,(lo,hi,lo,hi)) for p in shapes))/(U*U)
    assert abs(float(raw)-sum(p['exact_inner_void'] for p in V.values()))<1e-10
    return dict(panels=V,inner_sat_neighbor_checks=no_inner_overlap(shapes),exact_total_inner_void=float(raw),
                reported_upper=case['geometry']['gap_upper_area'])

def depth(P,L,position_guard=0,free_bearings=False):
    bounds=[]
    for r in P:
        if free_bearings:
            x,y,_=r
            hr=F(U,2)-F(501,1000)
            a,b,c,d=x-hr,y-hr,x+hr,y+hr
        else:
            p=shape(r)
            a,b=[min(x[i] for x in p) for i in (0,1)]
            c,d=[max(x[i] for x in p) for i in (0,1)]
        bounds.append((c-L-position_guard,a+position_guard,d-L-position_guard,b+position_guard))
    # Intersections of closed intervals in each coordinate reach their
    # maximum depth at a pair of lower endpoints; compute exactly.
    D0=sorted({a for a,_,_,_ in bounds});D1=sorted({c for _,_,c,_ in bounds})
    M=[0,None,None]
    for x in D0:
        X=sum(1<<j for j,(a,b,_,_) in enumerate(bounds) if a<=x<=b)
        for y in D1:
            Y=sum(1<<j for j,(_,_,a,b) in enumerate(bounds) if a<=y<=b)
            val=(X&Y).bit_count()
            if val>M[0]:M=[val,(x,y),X&Y]
    n=len(P)
    return dict(width=L/U,position_guard=position_guard/U,free_bearings=free_bearings,max_retained_upper=M[0],min_relocated_lower=n-M[0],
       necessary_retained_source_frame_origin=[float(q/U) for q in M[1]],
       outside_at_this_maximum=[j for j in range(n) if (M[2]>>j)&1==0],
       local_axis_depth_events=[len(D0),len(D1)])


def wall_profile(path,out):
    h,N,G=baseread(path)
    cases=[(L,r) for L in (9980000,9931520) for r in (0,2000,4000,6000,7000,7018,7020,10000,30000,34000,35000)]
    X=[depth(N,L,r,True) for L,r in cases]
    out.write_text(json.dumps(X,indent=2)+'\n')
    print([(w['width'],w['position_guard'],w['min_relocated_lower']) for w in X],flush=True)

def audit_solver():
    rr=random.Random(92113);rounds=0
    for v in range(2,13):
        for t in range(5):
            p=.1+.18*t;G=[0]*v
            for a,b in itertools.combinations(range(v),2):
                if rr.random()<=p:G[a]|=1<<b;G[b]|=1<<a
            for k in range(2,min(v,6)+1):
                legal=any(all(G[i]>>j&1 for i,j in itertools.combinations(c,2))
                          for c in itertools.combinations(range(v),k))
                for func in (check,smarter):
                    out,steps,hit=func(G,k,10000)
                    assert not hit and bool(out)==legal
                    if out:assert len(set(out))==k and all(G[i]>>j&1 for i,j in itertools.combinations(out,2))
                rounds+=1
    return rounds


def check_angle_oracle(path):
    from .refit_gate import matrices
    from .voidbudget import bins
    rr=random.Random(92113)
    S=bins(12)
    arc=[z[:2] for z in S]
    centers=[(rr.randrange(42),rr.randrange(42),sum(1<<j for j in rr.sample(range(len(arc)),3)))
             for _ in range(18)]
    src=Path(__file__).with_name('anglematrix.cpp')
    tmp=path/'anglematrix-audit'
    subprocess.run(['g++','-O3','-std=c++17',str(src),'-o',str(tmp)],check=True)
    M,_=matrices(centers,40000,arc,tmp,full=True)
    unit=[]
    for t,q in arc:
        J=shape([0,0,t])
        unit.append([(x*q/DON,y*q/DON) for x,y in J])
    total=0
    for a,b in itertools.combinations(range(len(centers)),2):
        X,Y,pi=centers[a];W,Z,pj=centers[b]
        C=[((X-W+u)*40000,(Y-Z+v)*40000) for u,v in itertools.product((-1,1),repeat=2)]
        if (abs(X-W)+1)**2+(abs(Y-Z)+1)**2<625:
            assert not M.get((a,b),{})
            continue
        for i,j in itertools.product(range(len(arc)),repeat=2):
            if (pi>>i)&(pj>>j)&1==0:continue
            pp=sorted(set((x+xx,y+yy) for x,y in unit[i] for xx,yy in unit[j]))
            def half(points):
                H=[]
                for p in points:
                    while len(H)>=2 and cross(*H[-2:],p)<=0:H.pop()
                    H.append(p)
                return H[:-1]
            hull=half(pp)+half(pp[::-1])
            collision=all(cross(x,y,p)>0 for x,y in cyclic(hull) for p in C)
            got=bool((M.get((a,b),{}).get(i,0)>>j)&1)
            assert got==not_collision(collision),(a,b,i,j)
            total+=1
    tmp.unlink()
    return total

def not_collision(value):return not value

def independent_pairs(primary,arbitrary):
    j=json.loads(arbitrary.read_text())
    row=next(x for x in j['cases'][0]['geometry']['layers'] if x['k']==2)
    if 'branches' not in row:return None
    ids=[u['ids'] for u in row['branches'] if u['certificate'] not in ('area','gridcover')]
    from .tri import capread,early_cover
    W=capread(primary.with_suffix('.txt'),ids,False)
    M=early_cover(ids,W,40000)
    assert all(not Z for _,Z,_ in M.values())
    return dict(independent_zero_triangle_branches=len(M))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("primary",type=Path);a.add_argument("out",type=Path)
    a.add_argument('--arbitrary2',type=Path);a.add_argument('--wall-motion-output',type=Path)
    z=a.parse_args();P=z.primary
    R=json.loads((P/'receipt.json').read_text())
    assert R['baseline']==PIN and R['v20']==V20
    D={}
    for c in R['cases']:
        n=c['n']
        src='planted.in' if n==8 else f'n{n}.in'
        D[n]=area_case(c,P/src)
        for f in ('source','positive'):
            if f not in c:continue
            assert sha(P/c[f]['file'])==c[f]['sha']
            assert all(p[2] is not None for p in c[f]['routes'].values())
    h,N,G=baseread(P/'n90.in')
    D['n90_mandatory_release']=[depth(N,L) for L in (10000000,9980000,9931520)]
    if z.wall_motion_output:wall_profile(P/'n90.in',z.wall_motion_output)
    D['clique_exhaustive_controls']=audit_solver()
    D['independent_minkowski_separation_comparisons']=check_angle_oracle(z.out.parent.resolve())
    if z.arbitrary2:D['independent_pairs']=independent_pairs(P/'n90.in',z.arbitrary2)
    z.out.write_text(json.dumps(D,indent=2)+'\n')
    print(D['n90_mandatory_release'],flush=True)
if __name__=='__main__':main()
