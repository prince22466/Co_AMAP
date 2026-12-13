"""Arithmetic replay of stair52. No pose, search, or third-party dependency."""
from fractions import Fraction as F
import json

h=F(1,2)
delta=F(697,1000)
lo=F(7071067811865475244,10**19)
hi=lo+F(1,10**19)
assert 2*lo**2<1<2*hi**2
assert h<delta<lo
assert 2*delta**2==F(971618,10**6)<1
assert hi-lo/2<h   # delta - x, with x>=d/2
assert (lo-h)/2>0  # min of delta(c+1)-A at delta=1/2,c=d
for t in (h,delta,lo,hi):
    A=(1+t)/2
    B=(1-t)/2
    # Match constant, linear, quadratic in c, using p,q orthonormal.
    assert (2*(h*h+B*B)-t*t/2,-2*A,2*(A*A-B*B))==(2*(A-t),-2*A,2*t)
    assert t*(lo+1)-A>0
assert 2+16*hi<12+2*lo
assert sum(7-i for i in range(1,7))==21
print(json.dumps(dict(banks=42,cap_at_7697=42+7,
    slot_diameter_squared=str(2*delta**2),
    constructive_at_7_plus_d=42+2+8,score_offer=False),indent=2))
