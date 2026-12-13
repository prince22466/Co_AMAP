"""One-hole proof: rational endpoint checks only, no layouts or search."""
from fractions import Fraction as F
import json

if not __debug__:
    raise RuntimeError("Enable assertions for the arithmetic replay")

# 7/10 < d = 1/sqrt(2) < 71/100. All expressions below are affine.
lo, hi = F(7, 10), F(71, 100)
assert 2*lo**2 < 1 < 2*hi**2
margins = {}
for d in (lo, hi):
    a = (1-d)/2
    assert 0 < a < F(1, 2)
    assert a + d/2 == F(1, 2)  # exceptional half-height
    assert d - (F(1, 2)-a) == d/2  # minimum projected half-width
    dx = 2*d - (F(1, 2)+a)
    assert dx == 5*d/2-1 > 0
    free = 14+d-13
    assert free == 1+d
    assert dx + d + d/2 == 4*d-1
    for z in (F(0), d/2):  # center height above the band's top
        assert 2*(d-z) + 2*(d-(d-z)) == 2*d
    bounds = {
        "disjoint_projections": 3*d - free,
        "meeting_projections": dx + d + d/2 - free,
        "two_same_side": 4*d - (free + d),
    }
    for key, value in bounds.items():
        assert value > 0
        margins[key] = min(value, margins.get(key, value))

full = 14-1
ordinary_caps = [full//2, full//2, (full-2)//2]
extras = max(i+n for i, n in enumerate(ordinary_caps))
assert 14**2-1 == 195 and extras == 7 and 195+extras < 203
print(json.dumps({
    "ordinary_caps_for_0_1_2_exceptional": ordinary_caps,
    "positive_length_margin_lower_bounds": {k:str(v) for k,v in margins.items()},
    "diamond_cap": extras, "total_cap_not_a_packing": 195+extras
}, sort_keys=True, indent=2))
