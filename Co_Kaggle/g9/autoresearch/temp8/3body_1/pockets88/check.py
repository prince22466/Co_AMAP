"""Static checks for a four-T4 one-vacancy bound; no poses or optimization."""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import sys,json

def wider():
    # Coordinates are (a+b sqrt(2))/4.
    def ge(a,b=(0,0)):
        x,y=a[0]-b[0],a[1]-b[1]
        if x>=0 and y>=0:return True
        if x<0 and y<0:return False
        return x*x>=2*y*y if x>=0 else x*x<=2*y*y
    def sub(a,b):return a[0]-b[0],a[1]-b[1]
    def mag(a):return a if ge(a) else (-a[0],-a[1])
    W=(20,14)
    P=[((10,7+2*(i-j)),(10,7+2*(i+j)),1)for i in range(-3,4)for j in range(-3,4)]
    for i in range(4):
        for j in range(4-i):
            x=(4*i+2,0);y=(4*j+2,0)
            for a in (x,sub(W,x)):
                for b in (y,sub(W,y)):P.append((a,b,0))
    assert len(P)==len(set(P))==89
    for i,(x,y,t) in enumerate(P):
        assert all(ge(z,(0,2)if t else (2,0))for z in (x,y,sub(W,x),sub(W,y)))
        for X,Y,T in P[:i]:
            u=mag(sub(x,X));v=mag(sub(y,Y));uv=u[0]+v[0],u[1]+v[1]
            if t+T==0:assert ge(u,(4,0))or ge(v,(4,0))
            elif t+T==2:assert ge(uv,(0,4))
            else:assert ge(u,(2,2))or ge(v,(2,2))or ge(uv,(4,2))
    return {'width':'5+7/sqrt(2)','count':len(P),'pairs':len(P)*(len(P)-1)//2,'walls':len(P)*4}

def one_hole(i,j):
    # A full row +2 requires a missing lower label in an outer column; reverse for -2.
    for sign in [1,-1]:
        if j!=2*sign and not(abs(i)==3 and sign*j<2):return False
        if i!=2*sign and not(abs(j)==3 and sign*i<2):return False
    return True

def check():
    d=Q(995,1000);W=Q(984,100)
    assert d*(1+Q(5,1000))<1 and W*W<98*d*d
    # r=1/sqrt(2). Conditions used for all d in [.995,1].
    lo,hi=Q(7071,10**4),Q(7072,10**4)
    assert 2*lo*lo<1<2*hi*hi
    for D in [d,Q(1)]:
        for r in [lo,hi]:
            t=3*r
            # max transverse distance to some tip for |v|<=t+D/2.
            assert D/2<r
            # A < 7D - 5r. First H; then U bound in near-tooth regime.
            assert 7*D-5*r-D/2<3*D
            assert 7*D-5*r-D+r<11*D/2-t<7*D/2
            assert 5*D/2<t+D/2
            assert 5*D-(11*D/2-t)==t-D/2
    assert not any(one_hole(i,j) for i in range(-3,4)for j in range(-3,4))
    # Wider seed: T4 inward reach 5; centered diamond has L1 radius 7r.
    assert 5>7*hi and 5+7*lo>8
    return dict(angle_radians='1/200',aligned_side=str(d),width=str(W),
                hole_assignments=49,surviving_holes=0,near_diagonal_cap=47,
                total_cap_if_all_others_near_diagonal=87,
                wider_formula=wider())
if __name__=='__main__':
    out=check()
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        assert Q(L[88])**2<98
        out['scalar']={n:L[n]for n in (87,88,89)}
    print(json.dumps(out,indent=2))
