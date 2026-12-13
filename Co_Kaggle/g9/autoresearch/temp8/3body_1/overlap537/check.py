"""Static exact controls, two 8 by 8 assemblies and the prescribed return area; no pose inputs."""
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

W=94660
h=W-23*M
A=12*M+h
D=11*M
P={}
def module(idx,O):
    for i in range(8):
        for j in range(8):
            P[idx,'core',i,j]=(O+A//2,M*(i-j),O+A//2,M*(i+j-7),1)
    for k in ('SW','SE','NW','NE'):
        for i in range(6):
            for j in range(6-i):
                x,y=M*i+U,M*j+U
                P[idx,k,i,j]=(O+(A-x if 'E' in k else x),0,
                              O+(A-y if 'N' in k else y),0,0)
module(0,0)
module(1,D)
for i in range(11):
    for j in range(11):
        P['fill','NW',i,j]=(i*M+U,0,A+j*M+U,0,0)
        P['fill','SE',i,j]=(A+i*M+U,0,j*M+U,0,0)
def drop(a,b):
    return {k:v for k,v in P.items()
            if not (k[:2]==(0,'NE') and max(k[2:])<a or k[:2]==(1,'SW') and max(k[2:])<b)}
X,B,F=drop(1,1),drop(0,2),drop(3,3)
assert (len(P),len(X),len(B),len(F))==(538,536,534,520)
conflicts={frozenset([(0,'NE',i,j),(1,'SW',j,i)]):[h,h] for i,j in [(0,1),(1,0)]}
boxleft=A-3*M
boxright=D+3*M
for k in set(P)-set(F):
    x,b,y,t,z=P[k]
    assert b==t==z==0 and min(x,y)-U>=boxleft and max(x,y)+U<=boxright
for corner in ('NW','SE'):
    assert all(('fill',corner,i,j) in F for i in range(11) for j in range(11))
assert boxleft<D<A<boxright and boxright-A==D-boxleft
area=Q((boxright-boxleft)**2-2*(D-boxleft)**2,M*M)
assert area==18-(1+Q(h,M))**2 and 15<area<16
report=dict(held=test((W,0),F,{}),nominal=test((W,0),X,conflicts),lower=test((W,0),B,{}),
            wall=str(Q(W,M)),seat_area_upper=str(area),collision_side=str(Q(h,M)),
            upper=len(F)+int(area))
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        sides={row['n']:row['L'] for row in csv.DictReader(fp)
               if row['n'] in ('534','537')}
    assert Q(sides['534'])<Q(W,M)<Q(sides['537'])
    report.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(report,indent=2,sort_keys=True))
