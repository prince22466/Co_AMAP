"""Exact static checks on the two synthetic strips and inequality endpoints."""
from fractions import Fraction as F
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
sha = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides = {"108":"10.904821012320367", "109":"10.949289580943372"}
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    with path.open() as f:
        assert {r['n']:r['L'] for r in csv.DictReader(f) if r['n'] in sides} == sides

W, H, pitch = F("10.908"), F("1.908"), F(".945")
c, s = F(21,29), F(20,29)
g = c+s
assert 10 <= W < 11 and 1 < H < 2 and H+9 == W
assert c*c+s*s == 1 and g < H and g+10*pitch < W and 2*pitch > g
assert (1+c*c-s*s+2*c*s)/2 == c*g
assert pitch*c+(H-g)*s > c*g > 1 and pitch*s+(H-g)*c > 1

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def strip(mirrored):
    units = []
    for i in range(11):
        x, y = g/2 + i*pitch, (H-g/2 if i%2 else g/2)
        assert min(x,W-x,y,H-y) >= g/2
        t = -s if mirrored and i%2 else s
        units.append(((x,y), ((c,t),(-t,c))))
    margins = []
    for (a,A),(b,B) in combinations(units,2):
        delta = (a[0]-b[0], a[1]-b[1])
        gap = max(abs(dot(n,delta))-sum(abs(dot(n,e)) for e in A+B)/2
                  for n in A+B)
        assert gap > 0
        margins.append(gap)
    assert len(margins) == 55
    return dict(count=90+len(units), pairs=len(margins), min_signed_gap=str(min(margins)))

p = H-1
hi = F(".415")
assert p == F(".908") and p*p > F(1,2)
assert (1+hi)**2 > 2
assert 1-p == F(".092") and 3-2*H == -F(".816") and 1-2*H == -F("2.816")
assert 2*p*hi < F("2.816")
assert 3-F("2.816")*hi+p*hi**2 > F("1.95")
assert F(".816")**2 < 4*F(".092")*F("1.95")
assert p-H+1 == 0 and (p+H)**2 < 8
assert 1+11*p > W

width = W+F(".000001")
assert F(sides["108"]) < W < width < F(sides["109"])
delta = F(sides["109"])-width
assert 109*F(".003954")**2 < delta**2 < 109*F(".003955")**2
print(json.dumps(dict(scalar_sha256=sha, scalar_spans=sides, held_rows=90,
                      upright_count=100, uniform_positive=strip(False),
                      alternating=strip(True), alternating_family_cap=101,
                      tilt_strip_horizontal_extent=str(g+10*pitch)),
                 sort_keys=True, indent=2))
