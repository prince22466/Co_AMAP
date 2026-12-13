"""One exact generated control, and analytic wall/chord inequalities. No search."""
from fractions import Fraction as Q
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import math, json, sys

c,s=Q(61971,63029),Q(11500,63029)
assert c*c+s*s==1 and s/(1+c)==Q(23,250)
W=14*c+s
P=c+s
S=W-P
D=(c-s)*S/2-5
T=P*S/2
H=P*W/2-Q(11,2)
ell=Q(457,500)

def seed():
    pts=[]
    def seat(j,i):
        x=P/2+c*i
        y=W/2+(j+s*(x-W/2))/c
        return (x,y)
    assert (T-6)//(c*s)==8 and (T-7)//(c*s)==2
    for j in range(-5,6):
        pts.extend(seat(j,i)for i in range(14))
    for j,n in [(6,9),(7,3)]:
        cap=[seat(j,i) for i in range(n)]
        assert all(s*x+c*(W-y)+Q(1,2)<=H for x,y in cap)
        pts.extend(cap)
        pts.extend((W-x,W-y) for x,y in cap)
    assert len(pts)==len(set(pts))==178
    walls=[z-P/2 for x,y in pts for z in [x,W-x,y,W-y]]
    assert min(walls)==0
    def sep(a,b):
        x,y=a[0]-b[0],a[1]-b[1]
        return max(abs(c*x+s*y),abs(c*y-s*x))-1
    gaps=[sep(a,b) for a,b in combinations(pts,2)]
    assert min(gaps)==0
    return dict(n=len(pts),terminal_rows=[9,3],walls=len(walls),pairs=len(gaps),
                zero_wall=walls.count(0),zero_pair=gaps.count(0))

def bound():
    assert 0<D<Q(118,1000)
    assert (5+D)==(c-s)*S/2
    assert 0<s<Q(1,2)
    B=(H+D-s*W)/c
    assert 0<B<Q(206,1000)
    assert (Q(1,2)-B)*c/s>Q(3,2)
    assert Q(3,2)-1>s
    # ell<sqrt(2)-1/2, and all center heights are below the third line.
    assert (ell+Q(1,2))**2<2
    assert (H+D)/c-Q(1,2)<3*ell
    assert H-D>2*ell*c and H<3*ell*c<H+D
    both=(4*H-6*ell*c)/s
    extra=(H+D-3*ell*c)/s
    assert both+extra<Q(28363,1000)<29
    # Guard price only: outward integer sqrt bracket.
    q=10**14;r=math.isqrt(184*q*q)
    d=14-W*Q(10000001,10000000)
    assert d>0
    lo=d*q/(r+1);hi=d*q/r
    assert Q(38737,10**7)<lo<hi<Q(38738,10**7)
    return dict(max_shift=str(D),max_narrow_overhang_y=str(B),
                first_two_lines_both_caps=str(both),third_line_bound=str(extra),
                combined_length_bound=str(both+extra),capacity=28,whole_max_at_most=182,
                guarded_counterfactual_open_interval=['.0038737','.0038738'])

if __name__=='__main__':
    out=dict(width=str(W),control=seed(),proof=bound())
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):z for n,z in (row.split(',') for row in f.decode().splitlines()[1:])}
        assert Q(L[178])<W and Q(L[184])==14
        out['scalar']={n:L[n] for n in (178,184)}
    print(json.dumps(out,indent=2))
