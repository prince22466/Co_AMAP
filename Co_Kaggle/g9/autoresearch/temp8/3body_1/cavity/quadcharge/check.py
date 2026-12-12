"""Rational check of span and marker bound; optionally authenticate prior receipts."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

SHA = {
    'exact.json': '241282588860bf07af87f181d92e72b15db30a12407e3618f7da1a37fdcbd5db',
    'checks.json': '9ffc1c5f54cbe9bc9a0e22ad770cc3bbb977e8b08903f37c609ba943ebbebc6c',
}
ROWS = [
    ['-1', '0', '0'],
    ['5/13', '-12/13', '10000007/67600000'],
    ['1', '-2/29', '25110017577/3770000000'],
    ['-1/2', '1', '2290001603/312000000'],
]


def require(test):
    if not test:
        raise ValueError('prior digest, coefficient or marker inequality failed')


if len(sys.argv) > 1:
    prior = {}
    for name, digest in SHA.items():
        raw = (Path(sys.argv[1]) / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest)
        prior[name] = json.loads(raw)
    require(prior['exact.json']['halfplanes'] == ROWS)
    require(prior['exact.json']['mixed'] == prior['checks.json']['witness']['mixed']['count'] == 49)

# Rewrite ax+by<=d as y<=U(x) or y>=L_i(x) by the sign of b.
left, lo1, lo2, top = [tuple(map(F, row)) for row in ROWS]
require(left == (-1, 0, 0) and lo1[1] < 0 and lo2[1] < 0 < top[1])


def line(row, x):
    a, b, d = row
    return (d-a*x)/b


# U-max(L1,L2) is concave, so endpoint minima suffice.
h = {x: line(top, x)-max(line(lo1, x), line(lo2, x)) for x in (0, 6, 7)}
require(line(top, 1)-line(top, 0) == F(1, 2))
require(min(h[0], h[6]) > F(15, 2))
require(min(h[6], h[7]) > 5)
# Adjacent terminal phases differ by 1/2 mod 1. One column has
# a marker <=1/2 below its top, hence eight markers; both have seven.
paired = 7+8
total = 3*paired+5
require(total == 50)
print(json.dumps(dict(prior_sha256=SHA, units_per_reserved_chamber=49,
                      span_at_x={x: str(v) for x, v in h.items()},
                      top_step='1/2', three_pair_lower=3*paired, last_lower=5,
                      generic_marker_lower=total, extra_markers_per_chamber=total-49),
                 indent=2))
