"""Rational signs only; no candidate coordinates or optimizer."""
import csv
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys

EXACT_HASH = "5189b3a21b917c7e63f5271d9952b67c4a3bae8b14a3baf5ec362d4612607140"
SPAN_HASH = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
EXACT = "10.99678339663160163638614289954819536274626795655576"
CONTEXT = {90: "9.994038766582888", 132: "11.976048383603418", 156: "12.977053087494674"}

def pinned(root):
    path = root / "research_astra_construction/channels111/final/s13.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXACT_HASH
    assert json.loads(path.read_text())["110"] == {"reason": "ok", "side": EXACT}
    path = root / "s13_scalar_spans_only.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SPAN_HASH
    with path.open() as stream:
        spans = {int(r["n"]): r["L"] for r in csv.DictReader(stream)}
    assert all(spans[n] == w for n, w in CONTEXT.items())

def down12(x):
    a, r = divmod(x * 10**12 // 1, 10**12)
    return f"{a}.{r:012d}"

def check(m, hundredths):
    n = m * (m-1)
    t = Q(hundredths, 100) * Q(22, 7*180)  # 22/7 > pi
    e = t + t*t/2
    b = 1 - e
    R = m*e
    assert m >= 4 and 0 < R <= Q(3,5) and t < Q(3,20)
    assert (m+1)*b > m and 2*R*R < 1 and 1-R > 0
    assert R + (1+R)*t < 1 and b > R
    cap = (m+1)*e*t
    comparator = Q(EXACT) if n == 110 else Q(CONTEXT[n])+Q(1,10**12)
    slack = m-cap-comparator
    assert slack > 0
    return dict(n=n, degrees=f"{hundredths//100}.{hundredths%100:02d}", t=str(t), b=str(b), R=str(R),
                max_width_saving=str(cap), width_floor_12dp=down12(m-cap),
                positive_slack_floor_12dp=down12(slack), comparator_source="literal v20" if n==110 else "span + 1e-12")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if len(sys.argv)>1:
        pinned(Path(sys.argv[1]))
    print(json.dumps(dict(literal_hash=EXACT_HASH, span_hash=SPAN_HASH,
                          checks=[check(*p) for p in [(11,93),(10,132),(12,243),(13,229)]]),indent=2))
