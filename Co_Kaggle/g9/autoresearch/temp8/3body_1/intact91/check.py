"""Static margins in the ten-run proof. No solver or packing files."""
import csv
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")

# Shared frame and half-angle endpoint.
c, s = F(99,101), F(20,101)
g = c+s
assert c*c+s*s == 1 and 10*c+s == 10 and s/(1+c) == F(1,10)
assert 10-F(11,2) < 5 and 10*g-20*c*s < 8
a,b = F("1.414213"),F("1.414214")
assert a*a < 2 < b*b
# Diagonal chord interval and concavity endpoints.
L = b/g
capacity = 10*b-20/L+10*L
assert capacity < F("9.49")
for j, low in [(7,F("1.19")), (5,F("1.10"))]:
    assert 8*low*low+(10*b-j)*low-20 < 0
assert 5+2*(F("1.19")+F("1.10")) == F("9.58")
# Opposite-fold SAT inequalities.
d0 = 1/b
assert 1+(1-d0)**2 < (1+d0/10)**2
assert 9-5*(g-1)**2 < F("8.85")
assert 10*g+c-s == F(1269,101)
assert (10*g+c-s)/b > F("8.88")
# Common horizontal fold: endpoints in s.
assert 10*(1+s/c)-20*s < 9 and 20-20*d0 < 9
sha = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides = {89:"9.949747468305842", 90:"9.994038766582888",
         91:"10.000000000000000", 110:"10.996783396631603"}
width = D("9.978001")
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    with path.open() as f:
        spans = {int(r['n']):r['L'] for r in csv.DictReader(f)}
    assert all(spans[n] == v for n,v in sides.items())
    winners = [n for k in range(9,32)
               for n in range(k*k+1,min(k*k+10,1000)+1)
               if D(spans[n]) > width+(k-9)]
    assert winners == [90,91,110]
with localcontext() as ctx:
    ctx.prec = 32
    gain = sum((D(sides[n])-(width+j))/D(n).sqrt()
               for n,j in ((90,0),(91,0),(110,1)))
print(json.dumps(dict(scalar_sha256=sha, scalar_spans=sides,
                      integer_width_control=9*10+1, shared_frame_run_cap=7,
                      independent_run_cap=8, nine_chords_needed_above="9.58",
                      available_below="9.49", guarded_what_if_only=str(gain)),
                 indent=2, sort_keys=True))
