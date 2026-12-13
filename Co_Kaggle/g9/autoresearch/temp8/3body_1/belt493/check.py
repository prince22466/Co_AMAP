"""No coordinates read. Exact controls; outward rational bounds for the belt."""
from fractions import Fraction as F
from itertools import product, combinations
import json

if not __debug__:
    raise RuntimeError("Enable assertions")

# Doubled world coordinates a+b*d, d=1/sqrt(2).
def add(x, y): return x[0]+y[0], x[1]+y[1]
def sub(x, y): return x[0]-y[0], x[1]-y[1]
def pos(x):
    a,b = x
    if a < 0: return -pos((-a,-b))
    if b < 0: return 1 if 2*a*a > b*b else -1
    return int(a > 0 or b > 0)
def mag(x): return x if pos(x) >= 0 else (-x[0],-x[1])

def sat(p, q):
    (x,y,(a,b)), (X,Y,(A,B)) = p,q
    u,v = sub(x,X),sub(y,Y)
    l,m = add(a,A),add(b,B)
    return max(pos(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))

def control(caps):
    W = (44,2)
    flat, tilt = ((1,0),(2,0)), ((0,2),(0,2))
    t = []
    for i,j in product(range(21),repeat=2):
        if i+j < 21:
            x,y = (2*i+1,0),(2*j+1,0)
            t.extend([(x,y,flat),(sub(W,x),sub(W,y),flat)])
    assert len(t) == 462
    n = 15-caps
    t.extend(((22,1+2*i),(22,1-2*i),tilt) for i in range(-n,n+1))
    if caps:
        a,b = (1,0),sub(W,(1,0))
        t.extend([(a,b,flat),(b,a,flat)])
    assert len(t) == 493
    for x,y,(a,_) in t:
        assert all(pos(sub(z,a)) >= 0 for z in (x,y,sub(W,x),sub(W,y)))
    k = contacts = 0
    for p,q in combinations(t,2):
        g = sat(p,q)
        assert g >= 0
        k += 1
        contacts += (g == 0)
    assert k == 121278
    return dict(width='22+1/sqrt(2)', held=420, teeth=42, caps=2*caps,
                diagonal=2*n+1, count=len(t), walls=4*len(t), pairs=k,
                contacts=contacts)

lo, hi = F(707106,10**6), F(707107,10**6)
assert 2*lo**2 < 1 < 2*hi**2
W, a = F('22.684'), F('1.191')
h, z, b, p = F('.5'), F('.691'), F('.191'), F('.309')
# Geometry of tips and walls; crest crossing.
assert (W-21)*hi < a and 2*(W-22)*hi < 1
assert (W-20)*hi-1 < F('.898')
assert a+h < 1+lo and 1 < h+lo
# End gap spans and interior gap spans, center v bounds.
assert (W-20)*hi-h-1 < F('.398') < h
assert 2*hi-1 < 1 and a-h == z and 2*z < 2 and 1-z == p
# Strong intrusion and midpoint exception.
assert a < lo+h and a-p < 1
assert z-h == b and 1-z == p and a-h == z
assert 2*z < 2*lo and (h-p)+b+z < 2*lo
# Empty preceding gap: all three mixed SAT separators unavailable.
du, dv = 2*hi-h-p, z+b
assert max(du,dv) < h+lo and du+dv < 1+lo
# Exact capacity of the relaxed occupancy words: end gaps at most 1,
# interior at most 2, and each 2 has a preceding 0.
dp = {0:0,1:1}
for j in range(1,22):
    dp = {m:m+max(v for prev,v in dp.items() if m<2 or prev==0)
          for m in range(2 if j==21 else 3)}
assert max(dp.values()) == 22
print(json.dumps(dict(controls=[control(False),control(True)],
                 target='22.684', crest_count=21, diagonal_cap=max(dp.values()),
                 granted_extra_caps=2, scoped_upper=420+42+22+2,
                 needed=493), indent=2, sort_keys=True))
