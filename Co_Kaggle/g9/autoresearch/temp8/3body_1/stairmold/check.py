"""Arithmetic sanity checks for README.md, not a geometric search."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

sources = {
    "research_astra_construction/switch68/sealed/receipt.json":
        "702b40d226c6ec78957fc77f211499b8530b4a22a4e1c4172adfe71b652db75b",
    "research_astra_construction/primal/final/diagnostic.json":
        "fd3134a7cc5da622812f96e2ecd3bc821e8f740ef19ec0dab658becc9217dc9b",
}
incumbent = "14.72437270910848861923132169163961664151587187612169"


def need(ok):
    if not ok:
        raise ArithmeticError("invalid scalar or endpoint")


if len(sys.argv) > 1:
    records = []
    for path, digest in sources.items():
        raw = (Path(sys.argv[1]) / path).read_bytes()
        need(hashlib.sha256(raw).hexdigest() == digest)
        records.append(json.loads(raw))
    source = records[0]["source"]
    need(source["source_L"] == "8 + 1/sqrt(2)")
    need(source["measured_inventory"] == [28, 28, 2, 9])
    ref = records[1]["submission13_at_202"]["v20"]
    need(ref[0] == 202 and ref[2:] == [incumbent, "ok"])

# All inequalities below are affine after endpoint substitution.
lo = F(7071067811865475244, 10**19)
hi = lo + F(1, 10**19)
need(0 < lo < hi and 2*lo*lo < 1 < 2*hi*hi)
for d in (lo, hi):
    need(3*d > 2 and d < 1)
    for delta in (d, (1+d)/2):
        peak = delta + 1 - 2*d
        need(peak < d and delta + peak < 1+d)
        C, D = 4*d - 2*delta, 1 + d
        need(C > 0 and C >= D - delta)       # mixed axial route, offset cancels
        need(1 + 3*d - 2*delta >= 2*d)        # no recess
        need(1 + C/2 >= 2*d)                 # recess, distinct gaps
        need(peak <= d)                    # axial end-cap charge
        need(D + 2*d + 2 - delta >= 6*d)      # r=2, at least one D route
        need(2*C + 2 >= 6*d)                  # r=2, two axial routes
        need(2*D + 2*(2-delta) >= 8*d)        # r=3; slope 2-2d>0
        need(2*d*2 - (2+d) == 3*d - 2)        # endpoint r=1, saving decreases
    need(8+d >= max(2+9*d, 12*d))
    need(2 + 18*d >= 14 + d and 2 + 18*d <= 14 + (1+d)/2)
    need(F("14.72792206135") < 2 + 18*d < F("14.72792206136"))
    need(2 + 18*d > F(incumbent) > 14+d)
    need(14*13+20 == 202 and 8*7+11 == 67)

print(json.dumps({
    "checks": "affine endpoint signs and equality example",
    "sources": sources,
    "n67_free_counts": {"upright_caps": 2+9, "no_caps": 11},
    "n202_sharp_family_width": "2+18/sqrt(2)",
    "n202_incumbent": incumbent,
    "score_offer": False,
}, indent=2))
