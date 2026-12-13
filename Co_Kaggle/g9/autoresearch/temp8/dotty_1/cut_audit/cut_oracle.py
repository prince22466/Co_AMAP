"""Finite best axis cuts through a frozen orthogonal periodic square layout.

Pads tile projections before constructing each cut mask, making proposed
origins conservative. The result is exact for midpoint cells of the guarded
interval arrangement, not for layout motion or for a skew torus.
"""
from math import cos, sin
from random import Random
import json

PAD = 1e-8

def arrangement(points, axis, period):
    pairs = [(v[axis] % period, (abs(cos(v[2]))+abs(sin(v[2])))*.5+PAD)
             for v in points]
    ends = sorted({0., period, *((c+d*h)%period for c,h in pairs for d in (-1,1))})
    masks = {}
    for a,b in zip(ends,ends[1:]):
        x = (a+b)*.5
        if not a < x < b:
            # Numerically indistinct cells do not supply a representable cut.
            continue
        mask = sum(1<<i for i,(c,h) in enumerate(pairs)
                   if abs((x-c+period*.5)%period-period*.5) <= h)
        masks.setdefault(mask,x)
    return masks

def optimize(points, px, py):
    xs=arrangement(points,0,px)
    ys=arrangement(points,1,py)
    x0=min(xs,key=int.bit_count); y0=min(ys,key=int.bit_count)
    out=min(((x|y).bit_count(),x|y,xs[x],ys[y]) for x in xs for y in ys)
    return dict(pierced=out[0], indices=[i for i in range(len(points)) if out[1]>>i&1],
                origin=list(out[2:]), independent=(x0|y0).bit_count(),
                unique_masks=[len(xs),len(ys)])

def check(points, px, py, result):
    x,y=result['origin']
    # Independent projected-vertex construction in recentered cell.
    actual=[]
    for i,(cx,cy,a) in enumerate(points):
        u=(cos(a),sin(a)); v=(-sin(a),cos(a))
        vx=[(cx-x)%px+.5*(s*u[0]+t*v[0]) for s in (-1,1) for t in (-1,1)]
        vy=[(cy-y)%py+.5*(s*u[1]+t*v[1]) for s in (-1,1) for t in (-1,1)]
        if min(vx)<=PAD or max(vx)>=px-PAD or min(vy)<=PAD or max(vy)>=py-PAD:
            actual.append(i)
    assert actual==result['indices'],(actual,result)

def main():
    rng=Random(1813)
    pin=((.5,.5,0),(.5,2.25,0),(2.25,.5,0),(2.25,2.25,0),(1.375,1.375,.7853981633974483))
    for k in range(32):
        ox=rng.random()*2.8;oy=rng.random()*2.8
        poses=[((x+ox)%2.8,(y+oy)%2.8,a) for x,y,a in pin]
        r=optimize(poses,2.8,2.8)
        check(poses,2.8,2.8,r)
        assert r['pierced']==0,r
    # General event-interval checks here concern projections only, not packing legality.
    wins=[]; ns=480
    for _ in range(ns):
        n=rng.randrange(3,28); x=rng.uniform(2.5,6.1); y=rng.uniform(2.5,6.1)
        p=[(rng.random()*x,rng.random()*y,rng.random()*1.5707963267948966) for i in range(n)]
        r=optimize(p,x,y)
        check(p,x,y,r)
        assert r['pierced']<=r['independent']
        if r['pierced']<r['independent']:wins.append(r['independent']-r['pierced'])
    print(json.dumps(dict(guard=PAD,planted_unpierced=32,projection_controls=ns,
                          joint_better=len(wins),maximum_fewer_pierced=max(wins,default=0)),sort_keys=True))
if __name__=='__main__':main()
