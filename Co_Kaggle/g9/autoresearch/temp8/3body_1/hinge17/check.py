"""One rational slot-release control, interval endpoints, conditional price only."""
from fractions import Fraction as F
from itertools import combinations
from math import comb,isqrt
import json

W=F('4.660')
H=W/2
a,b=H-1,H-2
c,s=F(4,5),F(3,5)
A=(c+s)/2
held,open_radius=a-A,F('.93')
assert held==F('.63') and c*c+s*s==1
def square(x,y,p=F(1),q=F(0)):
    assert p*p+q*q==1
    return (x,y),((p,q),(-q,p))
banks=[square(i*(H-x),j*(H-y)) for i in (-1,1) for j in (-1,1)
       for x,y in [(F('.5'),F('.5')),(F('.5'),F('1.5')),(F('1.5'),F('.5'))]]
def seats(r):
    return [square(r,0,c,s),square(-r,0,c,s),square(0,r,c,-s),square(0,-r,c,-s)]
def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]
def radius(U,n):
    return sum(abs(dot(n,u)) for u in U)/2
def sep(q1,q2):
    (x,U),(y,V)=q1,q2
    delta=(x[0]-y[0],x[1]-y[1])
    return max(abs(dot(delta,n))-radius(U,n)-radius(V,n) for n in U+V)
def audit(extra):
    q=banks+extra
    assert len({x for x,U in q})==len(q)
    walls=[H+sgn*dot(x,n)-radius(U,n)
           for x,U in q for n in [(1,0),(0,1)] for sgn in (-1,1)]
    pairs=[sep(p,r) for p,r in combinations(q,2)]
    assert len(walls)==len(q)*4 and len(pairs)==comb(len(q),2)
    assert min(walls)>=0 and min(pairs)>=0
    return dict(count=len(q),wall_tests=len(walls),pair_tests=len(pairs),
                zero_wall_gaps=walls.count(0),zero_pair_gaps=pairs.count(0),
                min_extra_wall=str(min(walls[len(banks)*4:])),
                min_extra_bank=str(min(sep(p,r) for p in banks for r in extra)),
                min_extra_extra=str(min(sep(p,r) for p,r in combinations(extra,2))))

def release():
    assert (c+s)*held < 1 and c*2*held>1
    q=seats(held)
    assert all(sep(i,j)<0 for i in q[:2] for j in q[2:])
    z=open_radius+A-a
    low=-(c-s)/2-z*s/c
    high=-(c-s)/2+z*c/s
    assert z==F('.30') and -b<low<high<b
    return dict(held=audit(q[:2]),released=audit(seats(open_radius)),
                axial_protrusion=str(z),mouth_y=list(map(str,[low,high])),
                max_adjacent_held_projection=str((c+s)*held))

def envelope():
    # Bound d=1/sqrt(2) outward; t is the variable half-span of ANY satellite.
    half=F(1,2)
    dmax=F('.708')
    assert half<dmax*dmax and 2*b<half/dmax
    assert 4*b*dmax<1 and a-half<1 and a-dmax>b
    assert a*a/2<1
    t0=F('.65')
    v2=half-t0*t0
    assert (2*(a-t0))**2*v2 < half**2
    # Endpoints of the concave clearance margin on [.5,.65].
    ends=[]
    for t in (half,t0):
        z=a-t
        need=z+1/(8*z)-t
        assert need>0 and half-t*t>need**2
        ends.append(str(half-t*t-need**2))
    return dict(t_upper=str(dmax),axis_strict_margin_lower=str(half-2*b*dmax),
                max_middle_projection=str(a*a/2),endpoint_squared_slacks=ends)

def conditional():
    # Pinned scalar S13 cell, 17 only. Not a packing, accepted score or measurement.
    width=F('4.675530093604554')
    gap=width-W*F(10000001,10000000)
    p=10**22
    r=isqrt(17*p*p)
    assert r*r<17*p*p<(r+1)**2
    assert F('.00376648793765199')<gap*p/(r+1)<gap*p/r<F('.00376648793765200')
    return dict(assumed_count=17,scalar=str(width),guarded_gap=str(gap),
                conditional_direct_interval=['.00376648793765199','.00376648793765200'])

if __name__=='__main__':
    print(json.dumps(dict(width=str(W),control=release(),proof=envelope(),
                          hypothetical=conditional()),sort_keys=True,indent=2))
