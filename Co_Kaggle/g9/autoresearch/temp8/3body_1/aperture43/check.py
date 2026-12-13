"""One exact synthetic control plus proof arithmetic. No search or layout inputs."""
from fractions import Fraction as F
from itertools import product,combinations
from math import comb
import json

k=6
h=F(49,50)
W=k+h
q=F(1,2)
rho=(1-h)/2
P=(1,2,3,3,4,5)
Q=(0,0,3,3,6,6)
assert W==F('6.98') and rho==F('.01')

def square(x,y,c=F(1),s=F(0)):
    assert c*c+s*s==1
    return (x,y),((c,s),(-s,c))

host=[square(i+q+h*(i>=P[j]),j+q+h*(j>=Q[i])) for i,j in product(range(k),repeat=2)]
middle=square(3+h/2,3+h/2,F(12,13),F(5,13))
low=square(1+h/2,F('.70'),F(4,5),F(3,5))
high=square(W-1-h/2,W-F('.70'),F(4,5),F(-3,5))

def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]

def rad(U,n):
    return q*sum(abs(dot(u,n)) for u in U)

def audit(added):
    tiles=host+added
    assert len({x for x,U in tiles})==len(tiles)
    Wg=[W*side+(1-2*side)*dot(x,n)-rad(U,n) for x,U in tiles
        for n in ((1,0),(0,1)) for side in (0,1)]
    assert len(Wg)==4*len(tiles) and min(Wg)>=0
    gs={'host_host':[],'host_extra':[],'extra_extra':[]}
    for i,j in combinations(range(len(tiles)),2):
        x,U=tiles[i]
        y,V=tiles[j]
        d=x[0]-y[0],x[1]-y[1]
        g=max(abs(dot(d,n))-rad(U,n)-rad(V,n) for n in U+V)
        assert isinstance(g,F) and g>=0
        key='host_host' if j<k*k else ('host_extra' if i<k*k else 'extra_extra')
        gs[key].append(g)
    assert sum(map(len,gs.values()))==comb(len(tiles),2)
    return dict(count=len(tiles),walls=[len(Wg),Wg.count(0),str(min(Wg))],
                pairs={a:[len(z),z.count(0),str(min(z))] for a,z in gs.items() if z})

def membership(tile):
    (x,y),_=tile
    cell=[(i,j) for i,j in product(range(k+1),repeat=2)
          if i<x<i+h and j<y<j+h]
    assert len(cell)==1
    return cell[0]

def slots():
    # A chord across any adjacent column/row needs a positive unoccupied strip.
    possible=[]
    for p,r in product(range(k+1),repeat=2):
        if not any(Q[i]==r for i in [p-1,p] if 0<=i<k): continue
        if not any(P[j]==p for j in [r-1,r] if 0<=j<k): continue
        possible.append((p,r))
    assert possible==[(1,0),(3,3),(5,6)]
    assert list(map(membership,[low,middle,high]))==possible
    return possible

def arithmetic():
    # sqrt(2) lies strictly between lo and hi.
    lo,hi=F('1.414'),F('1.415')
    assert lo*lo<2<hi*hi
    # t-hcs as function of w=c+s decreases for w>=1.
    assert q-h<0 and 1-h>0
    assert 2*h>hi and 2*(2*h-lo)**2<1
    # R and C are sums of row/column maxima of seam multiplicities.
    assert 5*5<4*7<=6*6
    D=7
    base=4*D*(lo-1)
    variation=rho*4*6
    assert base+variation>2*k*h
    return dict(midline_charge_strict_lower=str(base),
                variation_lower=str(variation),budget=str(2*k*h),
                deficit_strict_lower=str(base+variation-2*k*h),
                seam_diameter_sq_strict_upper=str(2*(2*h-lo)**2))

if __name__=='__main__':
    print(json.dumps(dict(width=str(W),control=audit([middle]),
        wall_release=audit([middle,low,high]),possible_same_host=slots(),
        proof=arithmetic()),indent=2,sort_keys=True))
