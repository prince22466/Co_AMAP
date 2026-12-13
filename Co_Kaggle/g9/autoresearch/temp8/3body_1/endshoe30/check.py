"""Standard-library rational sign check, not a geometry or optimizer run."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys


def require(ok):
    if not ok:
        raise ArithmeticError("constant, sign, identity or provenance check failed")


prior = "research_astra_construction/serrated30/final/receipt.json"
pinhash = "c085e7f9dd25ee501e021bb30f28248a0ce1496f8a73646f223bb2b3dc7555c4"
if len(sys.argv) > 1:
    src = (Path(sys.argv[1])/prior).read_bytes()
    require(hashlib.sha256(src).hexdigest() == pinhash)
    meta = json.loads(src)["baseline"]
    require(meta["n"] == 30 and meta["side_grid"] == 6 and
            meta["s13_has_30_rows"] is False)

# A < sqrt(2) < B. All strict inequalities below use the unfavorable end.
A = F(1414213562373095, 10**15)
B = A + F(1,10**15)
require(0 < A < B and A*A < 2 < B*B)
W,H = F("5.98"),F("1.91")
R = W-H
require(R == F("4.07") and B < H < 2)
for u in (A,B):
    g = 2*u-H
    f = F(3,2)+u-H
    require(0 < g < f and 2*g > B)
    require(f+H-F(1,2)-u/2 == 1+u/2)
    require(g+H-u == u)
    require(f+F(1,2) > u/2)       # end diamonds stay between lateral supports
    old, new = u+5*g, 1+2*f+3*g
    require(old-new == 3*u-4 and new == 4+8*u-5*H)
    require(new < W < old)
    require(F("6.006349") < old < F("6.006350"))
    require(F("5.763708") < new < F("5.763709"))
    p1 = f-F(1,2)
    p0 = 5*(u-F(1,2))-R
    require(F(".5010678") < p0 < F(".502") < p1 < min(H-1,u/2))
    require(p1-p0 > F(".0031457"))
    require(p1-F(".502") > F(".0022135"))
    require(F(1,2)+f+g-u/2 > 1)  # all following diamonds clear entrant's x strip
require(B/2 < R/5 < A-F(1,2) < B-F(1,2) < 1 and 4*W < 24)

# Common bearing mixed case: Q(s)-q = A2*s^2+B1*s+C0 positive on all reals.
q = F("1.93")
alpha = F("0.90")
A2 = F(1,2)+alpha**2/4
B1 = -alpha**2/2
C0 = 1+2*alpha-alpha**2-q
require((A2,B1,C0) == (F(".7025"),-F(".405"),F(".06")))
disc_margin = 4*A2*C0-B1**2
require(q < 2 and A2>0 and disc_margin > 0)

results = []
v = W/6
require(v == F(299,300))
for C in (R,F("4.094")):
    h = C/5
    require(B/2 < h < v < 1)
    require(4*h < C == 5*h and 5*v < W == 6*v)
    # P(w)=4w-2(h+v)-q(w^2-1) has second derivative -2q<0.
    p1 = 4-2*(h+v)
    p2_lower = 4*A-2*(h+v)-q  # w=sqrt(2), so w^2-1=1 exactly
    require(p1 > 0 and p2_lower > 0)
    capacity = 4*W+5*C
    require(22*q < capacity <= 23*q)
    results.append(dict(height=str(C),h=str(h),v=str(v),lines=[4,5],
                        taper_endpoint_positive_lower=[str(p1),str(p2_lower)],
                        capacity=str(capacity),strict_charge_23_above=str(23*q),
                        upper_count=22))
require(23*q-(4*W+5*R) == F(".12"))
require(23*q == 4*W+5*F("4.094") and F("4.094")-R == F(".024"))

print(json.dumps(dict(prior=prior,prior_sha256=pinhash,baseline="n30 S13 grid 6",
    sqrt2_strict_bounds=[str(A),str(B)], test_side=str(W), strip_height=str(H),
    strip_count=6,same_height_width_saving="3*sqrt(2)-4",
    nominal_old="11*sqrt(2)-9.55",nominal_new="8*sqrt(2)-5.55",
    aligned_hook_max="sqrt(2)-0.91",local_hook_pass=str(F(".502")),
    mixed_discriminant_margin=str(disc_margin),per_unit_strict_lower=str(q),
    rectangle_checks=results, deepest_strict_lower="5*sqrt(2)-6.57",
    second_deepest_strict_lower="0.024",full_packing_claim=False),indent=2))
