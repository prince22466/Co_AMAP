"""Interval test on two necessary angular supports; no positions or solver."""
from fractions import Fraction as F
from itertools import product
from decimal import Decimal as D, localcontext
from pathlib import Path
import csv
import hashlib
import json
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
R = 10**6
B = 9_377_000
T = F(663,100)
assert F(B,R)**2 > 2*T*T
assert (T+1)**2 < 2*(8*F(675,1000))**2
assert 2*F(563,100)**2 < 8**2
assert 2*F(39,100)/(1+F(39,100)**2) > F(675,1000)
assert 25+4*21+8*(2+3+3) == 173

def interval(i):
    # z=tan(angle/2), mesh 1/500 from 0 to .39 inclusive
    lo, hi, n = i, i+1, 500
    def ceildiv(a,b):
        return (a+b-1)//b
    return ((n*n-hi*hi)*R//(n*n+hi*hi),
            ceildiv((n*n-lo*lo)*R,n*n+lo*lo),
            (2*lo*n)*R//(n*n+lo*lo),
            ceildiv(2*hi*n*R,n*n+hi*hi))

cells = [interval(i) for i in range(195)]
def gap(a,b,A,B):
    # minimum possible |x-y| with x in [a,b] and y in [A,B]
    return max(0,a-B,A-b)

def bound(h,k,sign):
    best = [100*R*R]*4
    for (c,C,s,S),(q,Q,t,T) in product(cells,repeat=2):
        X = 2*B-8*(c+t)-h*s-k*q
        Y = 2*B-8*(s+q)-h*c-k*t
        if X<0 or Y<0:
            continue
        if sign == 1:
            P = c*t+s*q
            M = gap(c*q,C*Q,s*t,S*T)
        else:
            P = gap(c*t,C*T,s*q,S*Q)
            M = c*q+s*t
        margins = (8*R*R+8*P+k*M-C*X-S*Y,
                   h*R*R+8*M+k*P-S*X-C*Y,
                   8*R*R+8*P+h*M-T*X-Q*Y,
                   k*R*R+8*M+h*P-Q*X-T*Y)
        for i,v in enumerate(margins):
            best[i] = min(best[i],v)
    return best

results = {f"{h},{k},{sign}":bound(h,k,sign)
           for h,k in ((2,3),(3,2),(3,3)) for sign in (-1,1)}
minimum = min(min(v) for v in results.values())
assert minimum > 0
# Baseline L0=7+4√2: 12<L0<13, 8√2<L0, and a=4 exactly.
assert 5**2 < 2*4**2 < 6**2 and 4*4*2 < 7**2
assert 12 < F("12.630") < 13 and 2*6 < F("12.630")
assert sum(range(1,7)) == 21 and 13+12 == 25
sha = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides = {172:"13.614689853283599", 173:"13.656854249492392",
         200:"14.656854249492394", 229:"15.649818082210203", 260:"16.633520939839933"}
W = D("13.630001")
assert D(sides[172]) < W < D(sides[173])
if len(sys.argv)>1:
    path = Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    with path.open() as f:
        vals={int(r["n"]):r["L"] for r in csv.DictReader(f)}
    assert all(vals[n] == v for n,v in sides.items())
    winners = [n for k in range(13,32)
               for n in range(k*k+1,min(k*k+4,1000)+1)
               if D(vals[n]) > W + (k-13)]
    assert winners == [173,200,229,260]
with localcontext() as ctx:
    ctx.prec = 30
    gain = sum((D(sides[n])-(W+j))/D(n).sqrt()
               for j,n in enumerate([173,200,229,260]))
print(json.dumps(dict(width="13.630", baseline_width="8+4*sqrt(2)",
                      baseline_inventory=[25,84,64], scalar_sha256=sha,
                      guarded_what_if_only=str(gain), scalar_spans=sides,
                      boxes_per_case=len(cells)**2, margin_denominator=2*R*R,
                      positive_margin_numerators=results,
                      minimum_margin_numerator=minimum, unresolved_boxes=0),
                 sort_keys=True, indent=2))
