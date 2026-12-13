"""Static exact wider control and continuous yaw certificate inequalities; no pose inputs."""
import csv, hashlib, json, sys
from itertools import combinations
from fractions import Fraction as Q
from pathlib import Path
assert __debug__
# Coordinate pair (a,b) means (a + b/sqrt(2))/4000.
M=4000
U=M//2
def sign(a,b):
    if b<0: return -sign(-a,-b)
    z=a+b if a>=0 else b*b-2*a*a
    return (z>0)-(z<0)

def test(side,G,expected):
    L,B=side
    assert len(set(G.values()))==len(G)
    walls=[sign(x-(0 if z else U),k-(M if z else 0))
           for a,b,v,f,z in G.values() for x,k in [(a,b),(L-a,B-b),(v,f),(L-v,B-f)]]
    assert len(walls)==4*len(G) and min(walls)==0
    contacts=pairs=0
    bad={}
    for (i,(x,b,y,t,z)),(j,(u,e,v,f,k)) in combinations(G.items(),2):
        levels=[]
        for p,q in ((1,0),(0,1),(1,1),(1,-1)):
            a=p*(x-u)+q*(y-v)
            m=p*(b-e)+q*(t-f)
            if sign(a,m)<0:a,m=-a,-m
            levels.append(sign(a-(2-z-k)*U*(abs(p)+abs(q)),m-(z+k)*M))
        mx=max(levels)
        if mx<0:
            assert z==k==0 and b==e==t==f==0
            bad[frozenset((i,j))]=sorted([M-abs(x-u),M-abs(y-v)])
        contacts+=mx==0
        pairs+=1
    assert pairs==len(G)*(len(G)-1)//2 and bad==expected
    return dict(count=len(G),pairs=pairs,contacts=contacts,overlaps=len(bad),
                wall_tests=len(walls),wall_contacts=walls.count(0))

# Wider control from the independently specified stairmold formula.
w=(2*M,18*M)
G={}
for i in range(13):
    for j in range(13-i):
        x,y=i*M+U,j*M+U
        G['NW',i,j]=(x,0,w[0]-y,w[1],0)
        G['SE',i,j]=(w[0]-y,w[1],x,0,0)
G['SW']=(U,0,U,0,0)
G['NE']=(w[0]-U,w[1],w[0]-U,w[1],0)
for j in range(18):
    G['channel',j]=(M,(2*j+1)*U,M,(2*j+1)*U,1)
assert len(G)==202
control=test(w,G,{})
# d=1/sqrt(2), C=cos(pi/8), S=sin(pi/8)
a,b=Q('.70710678'),Q('.70710679')
C,S=Q('.92387952'),Q('.38268342')
assert 2*a*a<1<2*b*b
assert 2*C*C<1+a and 2*S*S<1-b
W0lo,W0hi=2+18*a,2+18*b
assert 14+b<W0lo<W0hi<15
B=9-11*a
assert B<Q('1.25')<min(Q('1.5'),2*a)
# Tip argument and strict meeting of v=0.
assert Q('.5')>1-a and Q('.5')<a
# Bound for all interior yaws by monotonicity on [0,pi/8].
threshold=(3*C+S-b)/2
assert threshold-B>Q('.00178')
# Endpoint proof, whole [0,pi/4]. 1-s/2 <= c, followed by
# (1+s/2)(3d+s) - 5(d+s)/2 >= d(3d/2-1)>0 for 0<=s<=d.
assert 1-Q('1.25')*b>0 and Q('1.5')*a-1>0
assert Q('1.5')>2*b
assert (3*a/2-Q(3,2))<0 and (3*b/2-Q(3,2))<0
assert (1+a/2)*(3*a+a)-Q(5,2)*(a+a) > 0
report=dict(wider=control,W0='2+18/sqrt(2)',W0_bounds=[str(W0lo),str(W0hi)],
            center_constant_upper=str(B),interior_threshold_lower=str(threshold),
            interior_margin_lower=str(threshold-B),chord_owners=20,
            interior_max_abs_yaw_degrees='22.5',end_max_abs_yaw_degrees='45')
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        ref=next(row['L'] for row in csv.DictReader(fp) if row['n']=='202')
    assert Q('.003549')<W0lo-Q(ref)<W0hi-Q(ref)<Q('.003550')
    report.update(s13_spans_sha256=sha,scalar_reference_202=ref)
print(json.dumps(report,indent=2,sort_keys=True))
