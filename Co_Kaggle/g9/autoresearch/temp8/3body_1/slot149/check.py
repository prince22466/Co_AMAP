"""One fixed arithmetic check. No fitting, contest coordinates or candidate files."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")

# All finite coordinates are integers in 1/80 units. U denotes an upright's
# lower-left corner, D a 45-degree tile's center. No trigonometry is rounded.
S, d = 80, 58
W = 12*S + d
nw = [(S*(i-1), S*j + d) for i in range(1,12) for j in range(i,12)]
se = [(S*i + d, S*j) for i in range(2,12) for j in range(i-1)]
A = 'LL HH LH LH LH LL HH LH LH LH LL HH'.split()
B = 'HL HL LL HH HL HL HL LL HH HL HL'.split()
def offset(i, flag):
    return S*i + {'L':0, 'H':d}[flag]
a = [(offset(i,x), offset(i,y)) for i,(x,y) in enumerate(A)]
b = [(offset(i,x), offset(i-1,y)) for i,(x,y) in enumerate(B,1)]
U = nw + se + a + b
D = [(S*i + d//2, S*j + d//2) for i,j in [(1,1),(4,3),(6,6),(9,8),(11,11)]]
assert [len(z) for z in (nw,se,a,b,D)] == [66,55,12,11,5]
assert len(U) == len(set(U)) == 144 and len(set(D)) == 5

wall_u = [w for x,y in U for w in (x,y,W-S-x,W-S-y)]
wall_d = [w for x,y in D for w in (x,y,W-x,W-y)]
dist_uu = [max(abs(X-x),abs(Y-y)) for (x,y),(X,Y) in combinations(U,2)]
dist_ud = [max(0,x-X,X-x-S)+max(0,y-Y,Y-y-S) for x,y in U for X,Y in D]
dist_dd = [abs(X-x)+abs(Y-y) for (x,y),(X,Y) in combinations(D,2)]
assert min(wall_u) >= 0 and min(dist_uu) >= S
assert min(wall_d) > 0 and 2*min(wall_d)**2 > S*S
assert 2*min(dist_ud)**2 > S*S
assert min(dist_dd)**2 > 2*S*S
assert len(wall_u)+len(wall_d) == 4*149
assert len(dist_uu)+len(dist_ud)+len(dist_dd) == 149*148//2
assert any(x == 0 for x,y in U) and any(x == W-S for x,y in U)
assert any(y == 0 for x,y in U) and any(y == W-S for x,y in U)

# Arithmetic underlying the continuous proof in README. Scaled by 1000.
M, r, gap, eps = 1000, 500, 725, 1
assert gap*S == d*M
lo, hi = 344,381
assert 4*lo**2+gap**2 < 4*r*r and hi == gap-lo
assert hi < r and lo+r > gap
assert 2*(hi-lo)**2 < M*M
# Marker owners near low/high sides of a slot.
L,H = 59,666
assert H == gap-L and hi-L == H-lo == 322
assert (hi-L)**2 + (hi+eps)**2 < r*r
assert (H-lo)**2 + (gap+eps-lo)**2 < r*r
assert L < H and gap+eps < 790 < 810 < M-eps
# Neighboring high-to-low index step; fixed-axis obstruction.
assert 0 < M-eps-(gap+eps) <= M+L-H < M
# U_i versus the high B_i or low B_i owner.
assert gap+eps-M < lo < hi < H and gap+eps-lo < r
assert L < lo < hi < M-eps and hi+eps < r

slots = []
for i in range(1,12):
    for j in range(1,12):
        if j > i:
            assert i <= 11 and (i+1)*M+gap < j*M+lo+r
        elif j < i-1:
            assert 2 <= i-1 <= 11 and (i-2)*M > j*M+hi-r
        else:
            slots.append((i+j,i,j))
assert sorted(z for z,i,j in slots) == list(range(2,23))
counts = Counter()
for (z,i,j),(Z,I,J) in combinations(slots,2):
    if abs(z-Z) >= 5:
        continue
    if i-j == I-J:
        assert abs(i-I) in (1,2)
        case = 'same lane ' + str(abs(i-I))
    else:
        delta = (I-i) if i == j else (i-I)
        assert delta in (-1,0,1,2)
        case = 'opposite V minus U index ' + str(delta)
    counts[case] += 1
assert sum(counts.values()) == 74
cap = 1 + (22-2)//5
assert cap == len(D)
assert [(x+y-d)//S for x,y in D] == [2,7,12,17,22]

pinned = '241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
sides = {'149':'12.707106781186559','150':'12.778174593052034'}
if len(sys.argv)>1:
    path = Path(sys.argv[1])
    assert sha256(path.read_bytes()).hexdigest() == pinned
    with path.open(newline='') as f:
        assert {k:v for k,v in csv.reader(f) if k in sides} == sides

print(json.dumps(dict(
    s13_scalar_sha256=pinned, s13_sides=sides,
    container='12.725', counts={'NW':66,'SE':55,'A':12,'B':11,'new':5},
    walls=len(wall_u)+len(wall_d), pairs=[len(t) for t in (dist_uu,dist_ud,dist_dd)],
    minimum_80ths=dict(upright_wall=min(wall_u), diamond_center_wall=min(wall_d),
        uu_Linf=min(dist_uu), ud_L1_to_box=min(dist_ud), dd_L1=min(dist_dd)),
    slots=len(slots), close_distinct_slot_pairs=counts, extra_cap_at_fixed_banks_and_144_uprights=cap,
    result='Arithmetic 149 only. No score candidate or parser run.'
),indent=2,sort_keys=True))
