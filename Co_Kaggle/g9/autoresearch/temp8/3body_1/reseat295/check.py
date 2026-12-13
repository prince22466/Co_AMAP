"""Two generated controls, two restricted center bands. No pose inputs."""
from itertools import product, combinations
import json

if not __debug__:
    raise RuntimeError("Enable assertions")

# All physical coordinates times 2000, stored as a+b/sqrt(2).
def add(x, y): return x[0]+y[0], x[1]+y[1]
def sub(x, y): return x[0]-y[0], x[1]-y[1]
def pos(x):
    a, b = x
    if a < 0: return -pos((-a, -b))
    if b < 0: return 1 if 2*a*a > b*b else -1
    return int(a > 0 or b > 0)
def mag(x): return x if pos(x) >= 0 else (-x[0], -x[1])

def sat(p, q):
    (x, y, (a, b)), (X, Y, (A, B)) = p, q
    u, v = sub(x, X), sub(y, Y)
    l, m = add(a, A), add(b, B)
    return max(pos(sub(mag(d), s)) for d, s in
               ((u,l), (v,l), (add(u,v),m), (sub(u,v),m)))

def control(shift):
    half = (17679, 0) if shift else (12000, 8000)
    W = add(half, half)
    def place(i, flip):
        t = (2000*i+1000, 0)
        return sub(W,t) if flip else t
    tiles = {}
    ranks = (7,12,5,10) if shift else (6,11,6,11)
    for r, (bank,e,f) in zip(ranks, [('SW',0,0), ('SE',1,0),
                                     ('NE',1,1), ('NW',0,1)]):
        for i,j in product(range(r),repeat=2):
            if i+j < r:
                tiles[bank,i,j] = place(i,e), place(j,f), ((1000,0),(2000,0))
    for i,j in product(range(-14,15,2), range(-7,8,2)):
        tiles['D',i,j] = (add(half,(0,1000*(i-j))),
                          add(half,(2000*shift,1000*(i+j))),
                          ((0,2000),(0,2000)))
    outside = {k for k,(x,y,(a,_)) in tiles.items()
               if min(pos(sub(t,a)) for t in (x,y,sub(W,x),sub(W,y))) < 0}
    assert outside == ({('D',14,7)} if shift else set())
    drop = outside | ({('SW',5,0),('SW',6,0)} if shift else set())
    bad, contacts, pairs = set(), 0, 0
    for i,j in combinations(tiles,2):
        s = sat(tiles[i], tiles[j])
        if s < 0: bad.add((i,j))
        if i not in drop and j not in drop:
            assert s >= 0
            pairs += 1
            contacts += int(s == 0)
    assert bad == ({(('SW',i,0),('SE',j,0)) for i,j in
                    [(5,11),(6,10),(6,11)]} if shift else set())
    n = len(tiles)-len(drop)
    assert n == 294-shift and pairs == n*(n-1)//2
    if shift:
        release = {k for k in tiles if k[0] in ('SW','SE') and k[2] == 0}
        release -= drop
        assert len(release) == 17
        release |= {('D',12,7), ('D',14,5)}
        held = set(tiles)-drop-release
        assert len(held) == 274
        assert {('D',10,7), ('D',12,5), ('D',14,3),
                ('NW',9,0), ('NE',4,0)} <= held
        assert {('NW',k,1) for k in range(9)} <= held
        assert {('NE',k,1) for k in range(4)} <= held
        assert {('SW',k,1) for k in range(6)} <= held
        assert {('SE',k,1) for k in range(11)} <= held
    return dict(width='17.679' if shift else '12+8/sqrt(2)', nominal=len(tiles),
                omitted=sorted(drop), overlap_edges=len(bad), count=n,
                wall_checks=4*n, pairs=pairs, contacts=contacts)

base, shifted = control(0), control(1)
# Bottom in units .0001: sqrt(.5^2-.3395^2)>.367; pitch>.991.
assert 5000**2-3395**2 > 3670**2
assert 1000**2-133**2 > 991**2 and 17*991 > 16679
# Top in units .0005, x0=(W+7d)/2, h=1+(23d-W)/2.
x0, h = (17679,7000), (-15679,23000)
assert pos(sub((19000,0),sub(x0,(0,6000)))) > 0
assert pos(sub(add(x0,(0,6000)),(26358,0))) > 0
assert pos(sub((2244,0),sub((0,4000),h))) > 0
# z<1.122; corner exclusion>.484, pitch>.782, scaled by .001.
assert 500**2-122**2 > 484**2
assert 1000**2-622**2 > 782**2 and 3*782 > 2679-2*484
print(json.dumps(dict(centered=base, shifted=shifted, held=274,
                 needed=21, bottom_cap=17, top_cap=3, local_total_cap=294),
                 sort_keys=True, indent=2))
