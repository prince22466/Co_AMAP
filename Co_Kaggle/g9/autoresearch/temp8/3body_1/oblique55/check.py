"""Conservative rational checks only. Optional input: S13 scalar table."""
import csv
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
scalars = {"11":"3.877083590022817", "54":"7.846667192843496",
           "55":"7.945771007503920"}
source = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source
    with path.open() as f:
        rows = {r["n"]:r["L"] for r in csv.DictReader(f) if r["n"] in scalars}
    assert rows == scalars

W = F("7.911")
widths = [F("3.957"), W-F("3.957"), F("3.962"), W-F("3.952")]
assert min(widths + [F("3.952"), W-F("3.962")]) == F("3.949")
assert F(scalars["11"]) < F("3.877084") < F("3.949")
assert 2*F("3.877084") < W
assert F(scalars["54"]) < W < F(scalars["55"])
low, high = F("1.414213"), F("1.414214")
assert low**2 < 2 < high**2
caps = []
for A in widths:
    p = A/4
    assert 0 < 2*(low-p) < 2*(high-p) < 1 and p < 1
    n = (3*W)//(2*(low-p))
    assert n == (3*W)//(2*(high-p))
    caps.append(n)
assert caps == [27,27,28,27]

p = widths[2]/4
w, c, q = F("1.407"), F(".775"), F(".85")
floor = 2*(low-p)
assert floor == F(".847426")
assert 2*(w-p) > q*(w*w-1)
assert F(".631")**2 < 1-c*c < (w-c)**2 < F(".633")**2
r = F(".2821")
assert q*w > F("0.5") and (low-q)/2 > r
assert p-r-w/2 < F(".005") and p-2*r < F(".427")
a,b = F("1.28"),F(".94")
assert c*(a+F(".005")) < 1
assert b*F(".631") > F(".427")*c
assert b*c + F(".427")*F(".633") == F(".998791") < 1
outer, inner = (W-w)//a+1, (W-w)//b+1
assert (outer,inner) == (6,7)
cheap = 2*(outer+inner)
margin = cheap*floor + (28-cheap)*q - 3*W
assert margin == F(".000076") > 0
gain_num = F(scalars["55"])-W-F(".000001")
assert F(".004688")**2*55 < gain_num**2 < F(".004689")**2*55
print(json.dumps(dict(width=str(W), scalar_input_sha256=source,
                      scalar_spans=scalars, synthetic_envelope_budget=44,
                      elementary_caps=caps, cheap_cap=cheap,
                      final_charge_margin_lower=str(margin),
                      held_upper=sum(caps[:2]), exchange_upper=27+caps[3]),
                 sort_keys=True, indent=2))
