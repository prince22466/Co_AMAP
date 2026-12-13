"""Exact arithmetic for the fixed mirrored launch, no geometry files."""
from fractions import Fraction as F
import json
if not __debug__: raise RuntimeError("Enable assertions")
c,s=F(45,53),F(28,53)
P,r=c+s,c-s
h=F(419,500)
a,b,W=2+h,1+h,13+h
assert c*c+s*s==1 and 0<s<c<1 and c>h and 1+P>b
A=(1-s*(s*b-c-1))/c
assert min(c+2*s,c*(1+s)+s)>A
E=(P*W+r*(b-s)-r*P)/2
D=(a+b-2*P+r)/P
assert 7<E-A<F(7795,1000) and 1<D<F(1628,1000)
fixed=11*12//2+12*13//2+4
cap=2*((E-A)//1)
assert fixed==148 and cap==14 and fixed+2*cap==176
print(json.dumps(dict(start_lower=str(A), end_upper=str(E),
    span_upper=str(E-A), transverse_spread_upper=str(D),
    bank_and_cap=fixed, per_arm_cap=cap, combined_cap=fixed+2*cap),
    sort_keys=True,indent=2))
