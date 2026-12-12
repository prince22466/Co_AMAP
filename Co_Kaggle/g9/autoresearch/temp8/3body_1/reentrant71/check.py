"""Static checks for a synthetic rank construction. No solver or input layouts."""
import csv
from fractions import Fraction as F
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
sha = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides = {"70":"8.880960371555584", "71":"8.944071557570323"}
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    with path.open() as f:
        assert {r['n']:r['L'] for r in csv.DictReader(f) if r['n'] in sides} == sides

W = F("8.902")
B = W-6
assert B == F("2.902") and B/2 > 1 and 8 <= W < 9
# Unit-grid cells have integer column spacing and integer spacing
# within the top six rows. The bottom two row starts differ by B/2.
assert B/2+1 <= B and B+6 == W
fixed = 8*6
assert (B/4+F(1,2))**2 < 2  # minimum w-c*s beats chamber half-height

# In units of d, squared lengths compare exactly to squared world lengths.
ranks = [(i,j) for j in (1,2,3) for i in range(1,12) if (i+j)%2 == 0]
assert len(ranks) == 17
crossing_count = 0
for i,j in ranks:
    assert min(i,j) >= 1 and (i+1)**2 <= 2*W**2 and (j+1)**2 <= 2*B**2
    crosses = (j-1)**2 < 2*(B/2)**2 < (j+1)**2
    assert crosses == (j in (2,3))
    crossing_count += int(crosses)
assert crossing_count == 11
pairs = [abs(i-x)+abs(j-y) for (i,j),(x,y) in combinations(ranks,2)]
assert len(pairs) == 136 and min(pairs) == 2
assert 12**2 < 2*W**2 < 13**2 and 4**2 < 2*B**2
assert 6+5+6 == len(ranks) and fixed+6*3 < 71

width = W+F("0.000001")
assert F(sides["70"]) < W < width < F(sides["71"])
diff = F(sides["71"])-width
assert 71*F(".004992")**2 < diff**2 < 71*F(".004993")**2
print(json.dumps(dict(scalar_sha256=sha, scalar_spans=sides, held_rows=fixed,
                      held_band=16, reentrant_band=len(ranks), crossing_count=crossing_count,
                      held_total=fixed+16, exchange_total=fixed+len(ranks),
                      internal_diamond_pairs=len(pairs), fixed_levels_cap=65,
                      free_three_levels_cap=66), indent=2, sort_keys=True))
