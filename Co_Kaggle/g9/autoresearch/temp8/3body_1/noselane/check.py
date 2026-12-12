"""Standard library, exact ordered Q[d] with d=1/sqrt(2)."""
from fractions import Fraction as F
from itertools import combinations, product
import json


# (a,b) denotes a + b*d. Walls, vertices and separating normals are
# axis or diagonal, so only rational scaling and addition are needed.
def q(a=0, b=0):
    return F(a), F(b)


def add(*xs):
    return tuple(map(sum, zip(*xs)))


def scale(t, x):
    return t*x[0], t*x[1]


def sgn(x):
    a,b = x
    if a < 0:
        return -sgn((-a,-b))
    if b >= 0:
        return int(a+b > 0)
    return int(2*a*a > b*b) - int(2*a*a < b*b)


def ge(x, y):
    return sgn(add(x, scale(-1,y))) >= 0


def dot(x, y, i, j):
    return add(scale(i,x), scale(j,y))


D = q(0,1)
R = F(10,7)
normals = ((1,0),(0,1),(1,1),(1,-1))


def support(diamond, i, j):
    return scale(max(abs(i),abs(j)), D) if diamond else q(F(abs(i)+abs(j),2))


def check(ts, paired=False):
    for x,y,t in ts:
        for i,j in normals:
            if not paired and j == 0 or paired and i*j != 0:
                continue
            h = q(1,2) if paired else q(1+R if i else 1)
            for sign in (-1,1):
                assert ge(h, add(scale(sign,dot(x,y,i,j)),support(t,i,j)))
    count = 0
    for (x,y,t),(u,v,b) in combinations(ts,2):
        for i,j in normals:
            gap = add(dot(x,y,i,j),dot(u,v,-i,-j))
            need = add(support(t,i,j),support(b,i,j))
            if ge(gap,need) or ge(scale(-1,gap),need):
                break
        else:
            raise AssertionError('no separating axis')
        count += 1
    return count


def lane(left, right):
    ts = [(q(F(a,2)), q(F(b,2)), False) for a,b in product((-1,1), repeat=2)]
    for sign,outer in ((-1,left),(1,right)):
        x = q(1+R,-1) if outer else q(1,1)
        ts.append((scale(sign,x),q(),True))
    return ts


# Exact p=2 positive controls and independent endpoints of the nose slides.
mixed = [check(lane(a,b)) for a,b in product((0,1), repeat=2)]
flat = [(q(F(-7,5)),q(),False)]
flat += [(q(F(i,5)), q(F(j,2)), False) for i in (-2,3) for j in (-1,1)]
flat_pairs = check(flat)
l, h = F(707,1000), F(708,1000)
assert 2*l*l < 1 < 2*h*h
assert 2*h < R < F(3,2)
assert h < F(3,4)
# At p=2 the length gap (2p+1)d - (p + 2R - 2d) is already
# positive; increasing p adds 2d-1 per column.
assert 7*l > 2 + 2*R and 2*l > 1

# Only this joined pair of chambers, with no sealed-nose divider.
joined = [(x, add(y,q(0,sign*2)), t)
          for sign in (-1,1) for x,y,t in lane(0,0)]
joined += [(q(sign,sign),q(),True) for sign in (-1,1)]
seam_pairs = check(joined,paired=True)
# Conservatively scaled bounds (thousandths), see README.
assert 4*h-2 < 1
assert 270**2 + 416**2 < 500**2
assert 375**2 + (416-86)**2 < 500**2
assert max(1708-1375,1916-1707) <= 333
assert 333**2 + (708-336)**2 < 500**2
assert (1916-1270)**2 + (2*336)**2 < 1000**2

print(json.dumps({
    'chamber_p': 2,
    'common_bearing_maximum': len(flat),
    'upright_control_pairs': flat_pairs,
    'mixed_count': 6,
    'four_mixed_endpoint_pair_counts': mixed,
    'joined_fixed_units': 12,
    'joined_maximum_with_fixed_units': len(joined),
    'joined_verified_pairs': seam_pairs,
    'ordinary_square_grid': 16,
    'score_offer': None
}, indent=2))
