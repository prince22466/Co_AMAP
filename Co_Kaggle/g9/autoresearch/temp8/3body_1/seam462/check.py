"""One arithmetic assembly and its two-line certificate; no optimization."""
from itertools import combinations
from fractions import Fraction as F
import json

# u=(x+y)/sqrt(2), v=(x-y)/sqrt(2). Coordinates a+b*d, d=1/sqrt(2).
def sign(a,b):
    if b<0:return -sign(-a,-b)
    if a>=0:return int(a>0 or b>0)
    return 1 if b*b>2*a*a else -1

def absol(a,b):
    return (a,b) if sign(a,b)>=0 else (-a,-b)

def geometry():
    tiles=[]
    def add(u,v,t,outer):
        tiles.extend([(u,v,t,outer),((31-u[0],-u[1]),(-v[0],-v[1]),t,outer)])
    for i in range(11):
        for j in range(11-i):
            add((0,i+j+1),(0,i-j),1,i+j==10)
    for k in range(9,16):
        for v in range(1-k,k):
            add((k,0),(v,0),0,k==9)
    assert len(tiles)==454 and len(set(t[:3] for t in tiles))==454
    assert sum(t for u,v,t,free in tiles if not free)==110
    assert sum(1-t for u,v,t,free in tiles if not free)==288
    # Exact retained rows on BOTH halves. Each slab spans [-a,a] with
    # a=u_center-1/2 on the lower side; no v gap. Its free wing has
    # width 0 at the low end and approaches 1 at the high end.
    assert sorted((b,e) for (a,b),(c,e),t,free in tiles
                  if t and not free and a==c==0) == sorted(
                    (i+j+1,i-j) for i in range(10) for j in range(10-i))
    for k in range(10,16):
        for center in (k,31-k):
            held=sorted(v for u,v,t,free in tiles
                        if u==(center,0) and not t and not free)
            assert held==[(j,0) for j in range(1-k,k)]
            a=F(2*k-1,2)
            assert F(2*held[-1][0]+1,2)==a
            assert F(2*held[0][0]-1,2)==-a
            if k==15:
                assert a==F(29,2) and a+1==F(31,2)
                assert a+F(1,2)==15
    for (a,b),(c,e),t,_ in tiles:
        for i,j in [(a,b),(31-a,-b)]:
            for z in (-1,1):
                assert sign(i+z*c-(1-t), j+z*e-t)>=0
    for ((a,b),(c,e),t,_),((f,g),(h,j),s,_) in combinations(tiles,2):
        X,Y=absol(a-f,b-g)
        Z,T=absol(c-h,e-j)
        if t==s==0:
            assert sign(X-1,Y)>=0 or sign(Z-1,T)>=0
        elif t==s==1:
            assert sign(X+Z,Y+T-2)>=0
        else:
            assert (sign(2*X-1,2*Y-2)>=0 or sign(2*Z-1,2*T-2)>=0
                    or sign(X+Z-1,Y+T-1)>=0)
    return dict(count=len(tiles),pairs=454*453//2,walls=454*4,
                held_each=[55,144],removed_each=[11,17])

def certificate():
    # 70710678/10^8 < d < 70710679/10^8.
    lo,hi=F(70710678,10**8),F(70710679,10**8)
    assert 2*lo*lo<1<2*hi*hi
    eps=F(1,500)
    t=F(15,2)
    assert t-1+eps<10*lo and 10*hi<t and t+eps<11*lo<t+1
    assert t+2==F(19,2)
    # First line cuts T10 only through its 10 outer tips, at v=(2i-11)d.
    # Hulls strictly disjoint and internal even at max halfwidth 11d-t.
    assert 11*hi-t<lo and 9*hi+(11*hi-t)<t
    assert 12*hi<F(17,2) # control: T11 clears first row
    assert F(1,2)<lo # center incircle excludes |v|=15 at u=15.5
    # Lower chord price 4d-2; upper available 4t+2-20(11d-t)+24 eps.
    need=32*(4*lo-2)
    avail=24*(t+eps)+2-220*lo
    assert need>avail and 2*(55+144+31)==460
    return dict(epsilon_open_upper=str(eps),available_below=str(avail),
                needed_above=str(need),strict_gap_above=str(need-avail),
                extra_per_half_at_most=31,full_upper=460)
print(json.dumps(dict(width='31/sqrt(2)',physical=geometry(),scope=certificate()),
                 indent=2,sort_keys=True))
