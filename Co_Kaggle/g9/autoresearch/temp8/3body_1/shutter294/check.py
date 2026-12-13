"""Generated n294 and its narrower base; arithmetic for the rank bound."""
from itertools import combinations, product
import json

if not __debug__:
    raise RuntimeError("Enable assertions")

# Store lengths as (a+b/sqrt(2))/1000. All products below are integer tests.
def add(x, y): return x[0]+y[0], x[1]+y[1]
def sub(x, y): return x[0]-y[0], x[1]-y[1]
def sign(x):
    a,b = x
    if a < 0: return -sign((-a,-b))
    if b < 0: return 1 if 2*a*a > b*b else -1
    return int(a > 0 or b > 0)
def mag(x): return x if sign(x) >= 0 else (-x[0],-x[1])

def check(full):
    half = (6000,4000) if full else (8820,0)
    W = add(half,half)
    def inward(i, flip):
        z = (1000*i+500,0)
        return sub(W,z) if flip else z
    # Stores center x, y and half supports on x/y and x+y/x-y.
    parts = []
    crests = []
    for fx,fy in product((0,1), repeat=2):
        r = 6 if fx == fy else 11
        for i,j in product(range(r),repeat=2):
            if i+j >= r: continue
            parts.append((inward(i,fx),inward(j,fy),(500,0),(1000,0)))
            if (fx,fy) == (0,1) and i+j == 10:
                x,y = (1000*(i+1),0),sub(W,(1000*(j+1),0))
                assert sub(y,x) == sub(W,(12000,0))  # v=H
                crests.append(sub(add(x,y),W))
    assert len(parts)==174 and crests==[(2000*i,0) for i in range(-5,6)]
    for i,j in product(range(-14,15,2),range(-7,8,2)):
        if not full and abs(j)==7: continue
        parts.append((add(half,(0,500*(i-j))),add(half,(0,500*(i+j))),
                      (0,1000),(0,1000)))
    n = len(parts)
    assert n == (294 if full else 264)
    for x,y,a,_ in parts:
        assert all(sign(sub(z,a)) >= 0 for z in (x,y,sub(W,x),sub(W,y)))
    pairs, contacts = 0,0
    for (x,y,a,b),(X,Y,A,B) in combinations(parts,2):
        l,m = add(a,A),add(b,B)
        U,V = sub(x,X),sub(y,Y)
        best = max(sign(sub(mag(d),r)) for d,r in
                   ((U,l),(V,l),(add(U,V),m),(sub(U,V),m)))
        assert best >= 0
        pairs += 1
        contacts += (best == 0)
    assert pairs == n*(n-1)//2
    return dict(width='12+8/sqrt(2)' if full else '17.640', count=n,
                wall_tests=4*n, pairs=pairs, contacts=contacts)

# H=(W-12)/sqrt(2), h=H-3. The lower chord bound 2*(sqrt(2)-h)
# applies at 17.640; check it and compare with half of each open span.
def relative_clearance(half):
    a,b=sub(add(half,half),(12000,0))
    assert b%2==0
    return (b//2-3000,a)
assert relative_clearance((6000,4000)) == (1000,0)
h = relative_clearance((8820,0))
chord = sub((0,4000), add(h,h))
assert sign(h)>0 and sign(sub((1000,0),h))>0
assert sign(sub(chord,(852,0)))>0 and sign(sub((1000,0),chord))>0
assert sign(sub((852,0),(0,1000)))>0
assert 12*2+264 == 288
print(json.dumps(dict(wide=check(True), narrow_base=check(False),
    crest_count_per_side=11, spans_per_side=12, lower_chord_strict='0.852',
    required_per_side=15, cap_per_side=12, scoped_total_cap=288),
    sort_keys=True, indent=2))
