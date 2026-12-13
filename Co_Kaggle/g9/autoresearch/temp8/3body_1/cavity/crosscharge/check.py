"""Cross-insert proof: symbolic signs, incidence, exact inequalities and S9 scalars.
No search, geometry inputs, external dependencies or pose outputs.
"""
from collections import Counter
import csv
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
import sys

PIN = "728ec909e4bae01e0cf3c87982761213231df6bfcfcc825db0701316ea3a4ff5"


def require(ok):
    if not ok:
        raise ArithmeticError("failed sign, incidence, scalar or provenance check")


# X,Y are extra-center offsets from (i+delta/2,j+delta/2).
# In corner (a,b), the upright has relative position
# (a/2+tx[a,b],b/2+ty[a,b]), |tx|,|ty|<=delta/2.
# The prescribed inequality is a(tx-X)+b(ty-Y)>=r, r=1/sqrt(2).
# Summing these signed terms must telescope into two differences per axis.
coeff = Counter()
for a in (-1, 1):
    for b in (-1, 1):
        coeff["X"] -= a
        coeff["Y"] -= b
        coeff["x", a, b] += a
        coeff["y", a, b] += b
        # The four inequalities each imply -aX-bY<=delta-r.
        require(F(abs(a)+abs(b), 2) == 1)
require(coeff["X"] == coeff["Y"] == 0)
require(all(coeff["x", -1, j] == -1 and coeff["x", 1, j] == 1
            and coeff["y", j, -1] == -1 and coeff["y", j, 1] == 1
            for j in (-1, 1)))

# Strict lower bound for sqrt(2). All sign tests use its unfavorable end.
s = F(1414213562373095, 10**15)
require(s*s < 2 < (s+F(1, 10**15))**2)
require(2-s < 1)                    # same-cell L1 diameter < one
require(3*(2*s-2) > 2)             # straight triple
require(8 < 6*s)                   # bent triple: 8*delta-4*sqrt(2)<2*sqrt(2)
require(F(2, 3)*2/(2-F(1, 3)) == F(4, 5))  # coefficient at delta0

# Check only finite label incidences, not placements. x-edge indices (i,j)
# refer to the gap from upright label (i,j) to (i+1,j); transpose for y.
for k in range(1, 32):
    incident = {}
    for i in range(1, k):
        for j in range(1, k):
            for e in (("x",i,j), ("x",i,j+1), ("y",i,j), ("y",i+1,j)):
                incident.setdefault(e, []).append((i,j))
    require(len(incident) == 2*k*(k-1))
    for (axis,i,j), cells in incident.items():
        opposite = (i,j-1) if axis == "x" else (i-1,j)
        exact = {p for p in ((i,j), opposite) if min(p)>=1 and max(p)<k}
        require(set(cells) == exact and len(cells) in (1, 2))

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[3]
raw = (root/"gaps.csv").read_bytes()
require(hashlib.sha256(raw).hexdigest() == PIN)
rows = list(csv.DictReader(io.StringIO(raw.decode())))
legacy = {int(z["n"]): F(z["submission_9_side"]) for z in rows}
require(len(rows) == 1000 and set(legacy) == set(range(1,1001)))

# Compare each actual k^2+D, not a threshold inferred from monotonicity.
# Delta>=2 sqrt(2)/3 is the primitive's width range, not a universal bound.
eligible = []
by_k = {}
for k in range(1, 32):
    count = 0
    for D in range(1, 1001-k*k):
        n = k*k+D
        factor = max(F(2,3), F(4*D,4*k+D))
        if 2*factor**2 >= 1:          # delta>=1 incompatible with floor W=k
            continue
        gap = k+factor*s-legacy[n]
        require(gap > 0)
        eligible.append((gap,n,k,D,str(factor)))
        count += 1
    by_k[k] = count
g,n,k,D,fac = min(eligible)
print(json.dumps(dict(scope="signed diagonal, interior, k^2 upright; S9 scalar only",
    gaps_sha256=PIN, delta_min="2*sqrt(2)/3", same_cell_diameter_upper="2-sqrt(2)",
    single_cell_charge="2*sqrt(2)", bound="D*(2*sqrt(2)-delta/2)<=2*k*delta",
    k_range=[1,31], compared=len(eligible), compared_per_k=by_k, s9_wins=0,
    closest_conservative_nonwin=dict(n=n,k=k,D=D,delta_factor=fac,
        s9_side_fraction=str(legacy[n]), margin_lower_microunits=int(10**6*g))),indent=2))
