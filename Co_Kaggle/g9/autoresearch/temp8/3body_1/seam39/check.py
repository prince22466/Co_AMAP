"""One exact h=157/200 synthetic 38 control and constants in README; no input."""
from fractions import Fraction as F
from itertools import combinations, permutations
from collections import Counter
import json

h = F(157,200)
W = 6+h
q = F(1,2)
assert (h-q)**2 + (h/2)**2 < q*q
assert 2*(1-h)**2 < 1
assert 1-h*h > (h/2)**2
counts = Counter(sum(abs(p[i]-p[i+1])==1 for i in [0,1])
                 for p in permutations(range(3)))
assert counts == {1:4,2:2}

tiles=[]
def put(name,x,y,c=F(1),s=F(0)):
    assert c*c+s*s==1
    tiles.append((name,(x,y),((c,s),(-s,c))))

# The two interior occupants have different rational bearings.
for i in range(6):
    for j in range(6):
        if any(min(i,j)>=a and max(i,j)<=a+1 for a in [0,3]):
            continue
        put('filler', i+q+(h if i>=j else 0), j+q+(0 if i>=j else h))
for a,c,s in [(0,F(12,13),F(5,13)),(3,F(4,5),F(-3,5))]:
    assert h*(c+abs(s))>1
    for i in (0,1):
        for j in (0,1):
            put('corners',a+q+i*(1+h),a+q+j*(1+h))
    put('angled',a+1+h/2,a+1+h/2,c,s)
assert len({x for _,x,_ in tiles})==len(tiles)==38

def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]
def radius(U,n):
    return q*sum(abs(dot(u,n)) for u in U)

walls=[]
for _,x,U in tiles:
    for j,n in enumerate([(1,0),(0,1)]):
        walls.extend([x[j]-radius(U,n), W-x[j]-radius(U,n)])
assert min(walls)>=0 and len(walls)==152
pairs={}
for (a,x,U),(b,y,V) in combinations(tiles,2):
    delta=x[0]-y[0],x[1]-y[1]
    gap=max(abs(dot(delta,n))-radius(U,n)-radius(V,n) for n in U+V)
    assert gap>=0 and isinstance(gap,F)
    pairs.setdefault('/'.join(sorted((a,b))),[]).append(gap)
assert sum(map(len,pairs.values()))==703
print(json.dumps(dict(width=str(W),control=38,
    inventory=dict(Counter(a for a,_,_ in tiles)),
    walls=[len(walls),walls.count(0),str(min(walls))],
    pairs={k:[len(v),v.count(0),str(min(v))] for k,v in pairs.items()},
    closest_corner_upper_squared=str((h-q)**2+(h/2)**2),
    same_seam_diameter_upper_squared=str(2*(1-h)**2),
    opposing_phase_lower_squared=str(1-h*h),
    forced_neighbor_pairs_among_six_permutations=dict(counts)),
    sort_keys=True, indent=2))
