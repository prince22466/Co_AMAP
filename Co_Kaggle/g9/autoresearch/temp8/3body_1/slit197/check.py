"""Exact Z + Z/sqrt(2) sign arithmetic; no pose inputs."""
from itertools import product,combinations
from fractions import Fraction as F
import json
if not __debug__:
    raise RuntimeError("Enable assertions")
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def pos(x):
    a,b=x
    if a<0: return -pos((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if pos(x)>=0 else (-x[0],-x[1])

W=(22,10)                      # doubled coordinates
upright=((1,0),(2,0))          # x support, x+y support
diamond=((0,2),(0,2))
def wall(k,end):
    x=(2*k+1,0)
    return sub(W,x) if end else x
tiles=[]
for i,e in product(range(3),range(2)):
    tiles.extend((wall(i,e),wall(j,0),upright) for j in range(14))
    tiles.extend((wall(j,0),wall(i,e),upright) for j in range(3,11))
for i,j,e,f in product(range(4),range(4),range(2),range(2)):
    if i+j<4: tiles.append((wall(i+3,e),wall(j+3,f),upright))
for i,j in product(range(-2,3),repeat=2):
    tiles.append(((11,5+2*(i-j)),(11,5+2*(i+j)),diamond))
assert len(tiles)==197
for x,y,(a,_) in tiles:
    assert min(pos(sub(t,a)) for t in (x,y,sub(W,x),sub(W,y)))>=0
pairs=0
for (x,y,(a,b)),(X,Y,(A,B)) in combinations(tiles,2):
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    assert max(pos(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))>=0
    pairs+=1
assert pairs==19306
d0,d1=F(707106,10**6),F(707107,10**6)
assert d0*d0<F(1,2)<d1*d1
p=F(527,1000)
assert p<d0 and 1+p-d0<1
r=F(1,5)
assert 6 < 6+d0-r and 6+d1-r < 7
assert 7 < 14+p-6-d1-r and 14+p-6-d0-r < 8
print(json.dumps(dict(width="11+5/sqrt(2)",units=len(tiles),pairs=pairs,
             walls=4*len(tiles),target="14.527",minimum_tip_y_gt=str(6+d0),
             maximum_tip_y_lt=str(7+p-d0),unavailable_y=["6.527","7"],
             example_vertical_capacity=[6,7]),sort_keys=True,indent=2))
