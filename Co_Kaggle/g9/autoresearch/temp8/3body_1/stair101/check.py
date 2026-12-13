"""Reproduce the existing n101 terminal-charge screen; no candidate poses."""
import csv
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
import hashlib
import io
import json
from math import isqrt
from pathlib import Path
import sys

# Grid coordinates in units of 1/M; c,s in 1/B; all output V in 1/Z.
M = 5000
W = 52641                   # 10.5282 M
R = 10**14
q = isqrt(17*R*R)
assert q*q < 17*R*R < (q+1)**2
B = 14*R
c0,c1 = 9*R+q,9*R+q+1
s0,s1 = 9*R-q-1,9*R-q
Z = B*M
H = 9*Z//14
assert 14*H==9*Z

# Seven bridges: 9/7 tangent pitch; lower-taper bound at the
# first competitive pair. The constant term increases thereafter.
d0,d1 = F(13*R-2*q-2,9*R),F(13*R-2*q,9*R)
a0,a1 = F(7*(q-4*R),9*R),F(7*(q+1-4*R),9*R)
assert F(5281987,10**7) < d0 < d1 < F(W-10*M,M)
assert F(95748,10**6) < a0 < a1 < F(95749,10**6)
assert F(c0,s1)*(F(9,7)+a0-1)>F(1026,1000)>F(59,100)>F(q+1,7*R)
assert F(c0,s1)*F(9,7)>F(q+1,7*R)


def up(n,a,b):
    # Numerator in 1/Z, denominator in [a,b]/B. Always round upward.
    return -((-n*B)//(a if n>=0 else b))


def down(n,a,b):
    return -up(-n,a,b)


def charges(left,right):
    # This slab contains U=j+p for the entire closed phase interval.
    # Return one outward V-interval bound for the walls, SE and NW;
    # remove only open intervals excluded throughout the phase bin.
    low=max(down(H-s1*right,c0,c1),down(c0*left-W*B+H,s0,s1))
    high=min(up(W*B-H-s0*left,c0,c1),up(c1*right-H,s0,s1))
    caps=[None]
    for b in range(1,6):
        lo,hi=low,high
        for i in range(1,b+1):            # SE
            x,y=W-i*M,(b+1-i)*M
            lo=max(lo,min(down(c0*left-B*x+H,s0,s1),
                          down(B*y+H-s1*right,c0,c1),c0*y-s1*x+Z//2))
        for i in range(1,11-b):           # NW
            x,y=i*M,W-(11-b-i)*M
            hi=min(hi,max(up(c1*right-B*x-H,s0,s1),
                          up(B*y-H-s0*left,c0,c1),c1*y-s0*x-Z//2))
        caps.append((lo,hi))
    sw,ne=[[]],[[]]
    for t in range(1,6):
        sw.append([])
        ne.append([])
        for i in range(1,t+1):
            x,y=i*M,(t+1-i)*M
            if right*B<c0*x+s0*y+Z//2:
                p=up(c1*right-B*x-H,s0,s1)
                r=down(B*y+H-s1*right,c0,c1)
                if p<r:
                    sw[t].append((p,r))
            x,y=W-x,W-y
            if left*B>c1*x+s1*y-Z//2:
                p=up(B*y-H-s0*left,c0,c1)
                r=down(c0*left-B*x+H,s0,s1)
                if p<r:
                    ne[t].append((p,r))
    return caps,sw,ne


def count(one,b,f,g):
    caps,sw,ne=one
    lo,hi=caps[b]
    n=0
    for p,r in sorted(sw[f]+ne[g]):
        n+=max(0,1+(min(hi,p)-lo)//Z)
        lo=max(lo,r)
    return n+max(0,1+(hi-lo)//Z)


def sweep():
    # 0 <= U <= 9W/(7M) < 14; 0<=p<1 => 0<=j<=13.
    assert 9*W<14*7*M
    def tri(t):
        return t*(t+1)//2
    table={}
    for i in range(500):
        cols=[charges(M*j+10*i,M*j+10*(i+1)) for j in range(14)]
        for b in range(1,6):
            for f in range(b+1):
                for g in range(b+1):
                    by_col=[count(z,b,f,g) for z in cols]
                    fixed=tri(b)+tri(10-b)+tri(f)+tri(g)
                    total=fixed+sum(by_col)
                    if b not in table or total>table[b]['upper']:
                        table[b]=dict(upper=total,f=f,g=g,phase_bin=i,bank_count=fixed,
                                      tilted_upper_by_column=by_col)
    assert [r['upper'] for r in table.values()]==[95,96,96,96,97]
    return table


def scalar(folder):
    getcontext().prec=60
    raw=(folder/'s13_scalar_spans_only.csv').read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    assert h=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    L={int(n):D(w) for n,w in list(csv.reader(io.StringIO(raw.decode())))[1:]}
    hypothetical={}
    for j in range(10,32):
        n=j*j+1
        w=D(W)/M+j-10
        if w<L[n]:
            hypothetical[n]=dict(old=str(L[n]),conditional=str(w),gain=str((L[n]-w)/D(n).sqrt()))
    assert len(hypothetical)==11
    return dict(binary64_source_hash=h,conditional_only=hypothetical,
                sum=str(sum(D(c['gain']) for c in hypothetical.values())))


if __name__=='__main__':
    report=dict(screen='fixed n101, W=10.5282, 500 closed phase bins, no positions',
                sqrt17_lower_numerator=q,sqrt17_denominator=R,by_SE=sweep(),
                potential=scalar(Path(sys.argv[1])))
    print(json.dumps(report,indent=2))
