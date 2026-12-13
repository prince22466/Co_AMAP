"""Exact rational rotor controls, no files read, no optimization or external poses."""
from fractions import Fraction as F
from collections import Counter
from itertools import product,combinations
from math import floor,comb,isqrt
import json

c,s=F(24,25),F(7,25)
t=F(1,2)
W=8*c+s
H=W/2
peak=4*s+t*c
quarter=range(4)
direction=((c,s),(-s,c))
upright=((F(1),F(0)),(F(0),F(1)))
assert c*c+s*s==1 and H==F('3.98') and peak==F('1.60')
assert -H+s==t*s-4*c and (t+s*(H-s))/c==peak and s<1
indices=range(-7,8,2)

def rot(v,n):
    x,y=v
    for _ in range(n%4): x,y=-y,x
    return x,y

def offset(p,q):
    return -(p*c+q*s)*t,(p*s-q*c)*t

def orbit_inventory():
    counts=Counter()
    for p,q in product(indices,repeat=2):
        A,B=offset(p,q)
        if max(abs(A),abs(B))+peak>H: continue
        positive=[]
        for i in quarter:
            u,v=rot((p,q),i)
            assert offset(u,v)==rot((A,B),i)
            if u>0 and v>0: positive.append((u,v))
        assert len(positive)==1
        counts[positive[0]]+=1
    assert counts==Counter({(p,q):4 for p in (1,3) for q in (1,3,5)})
    return counts

def rods(p,q):
    A,B=offset(p,q)
    horizontal={(i*c*t,B+i*s*t) for i in indices}
    vertical={(A-i*s*t,i*c*t) for i in indices}
    assert horizontal & vertical == {(-p*c*t,-q*c*t)}
    assert len(horizontal|vertical)==15
    return [(v,direction) for v in sorted(horizontal|vertical)]

def quadrant(A,B):
    # All centers in the upper-right chamber can round up to one of these rows.
    # Row cap is attained at x=lo,lo+1,... ; inclusion of equality permits contact.
    counts=[]
    seats=[]
    for j in range(7):
        w=H-1-j  # inward y coordinate at bottom of this unit row
        lo=max(-H+t,A+(t-s*max(w,-H+s))/c+t)
        hi=H-t if w>=B+peak else min(H-t,(c*(w-B)-t)/s-t)
        m=max(0,1+floor(hi-lo))
        assert lo+m>hi and (not m or lo+m-1<=hi)
        counts.append(m)
        seats.extend((lo+i,w+t) for i in range(m))
    return counts,seats

def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]
def radius(U,n):
    return t*sum(abs(dot(u,n)) for u in U)
def separation(P,Q):
    # Independent SAT replay. No row or chamber logic enters this test.
    x,U=P
    y,V=Q
    delta=x[0]-y[0],x[1]-y[1]
    return max(abs(dot(delta,n))-radius(U,n)-radius(V,n) for n in U+V)

def audit(tiles):
    assert len(set(x for x,U in tiles))==len(tiles)
    walls=[H+sgn*dot(x,n)-radius(U,n)
           for x,U in tiles for n in upright for sgn in (-1,1)]
    assert len(walls)==4*len(tiles) and min(walls)>=0
    assert all(max(dot(x,n)*sgn+radius(U,n) for x,U in tiles[:15])==H
               for n in upright for sgn in (-1,1))
    records={'rod_rod':[], 'rod_fill':[], 'fill_fill':[]}
    for i,j in combinations(range(len(tiles)),2):
        key='rod_rod' if j<15 else ('rod_fill' if i<15 else 'fill_fill')
        gap=separation(tiles[i],tiles[j])
        assert isinstance(gap,F) and gap>=0
        records[key].append(gap)
    assert len(records['rod_rod'])==comb(15,2)
    assert sum(map(len,records.values()))==comb(len(tiles),2)
    return dict(walls=[len(walls),walls.count(0),str(min(walls))],
                pairs={k:[len(v),v.count(0),str(min(v))] for k,v in records.items()})

def run(p,q):
    A,B=offset(p,q)
    tiles=rods(p,q)
    rows=[]
    for i in quarter:
        counts,seats=quadrant(*rot((A,B),i))
        rows.append(counts)
        tiles.extend((rot(v,-i),upright) for v in seats)
    totals=list(map(sum,rows))
    assert len(tiles)==15+sum(totals)
    return dict(offset=[str(A),str(B)],row_caps=rows,quadrants=totals,
                count=len(tiles),**audit(tiles))

def main():
    inv=orbit_inventory()
    results={f'{p},{q}':run(p,q) for p,q in sorted(inv)}
    assert max(r['count'] for r in results.values())==48
    assert results['3,1']['count']==47 and results['3,3']['count']==48
    # Conditional direct comparison only; never invoiced as a result.
    scale=10**22
    a=isqrt(57*scale*scale)
    saving=8-W*F(10000001,10000000)
    assert F('.00529')<saving*scale/(a+1)<saving*scale/a<F('.00530')
    print(json.dumps(dict(width=str(W),allowed_signed_pivots=sum(inv.values()),
                          excluded_by_walls=64-sum(inv.values()),orbits=results,
                          guarded_direct_if_57_only=['.00529','.00530']),
                     sort_keys=True,indent=2))
if __name__=='__main__': main()
