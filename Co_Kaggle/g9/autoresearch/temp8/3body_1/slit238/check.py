"""Static exact controls, prescribed chamber cut and conditional price; no pose inputs."""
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

wide=(11*M,7*M)
W=(63620,0)
def generate(side,n):
    L,B=side
    assert n in (4,7)
    G={}
    for i in range(14):
        for j in range(n):
            u,v=(2*i-13)*U,(2*j+1-n)*U
            G['panel',i,j]=(L//2,B//2+u-v,L//2,B//2+u+v,1)
    for corner,r in [('SW',5),('NE',5),('NW',10 if n==7 else 12),('SE',10 if n==7 else 12)]:
        for i in range(r):
            for j in range(r-i):
                if r==12 and max(i,j)==11:continue
                x,y=i*M+U,j*M+U
                G[corner,i,j]= (L-x if 'E' in corner else x,B if 'E' in corner else 0,
                                 L-y if 'N' in corner else y,B if 'N' in corner else 0,0)
    return G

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

A=generate(wide,7)
G=generate(W,4)
# IDs for retained T5 end, removed T11 end, retained T12 neighbor.
roles={
    'west':(('SW',0,4),('NW',0,10),('NW',1,10)),
    'south':(('SW',4,0),('SE',10,0),('SE',10,1)),
    'east':(('NE',0,4),('SE',0,10),('SE',1,10)),
    'north':(('NE',4,0),('NW',10,0),('NW',10,1))}
old={frozenset(r[:2]):[380,M] for r in roles.values()}
removed={r[1] for r in roles.values()}
free={i for r in roles.values() for i in r}
B={k:v for k,v in G.items() if k not in removed}
F={k:v for k,v in G.items() if k not in free}
assert (len(A),len(G),len(B),len(F))==(238,238,234,226)
assert sum(k[0]=='panel' for k in F)==56
# Check the actual two returned units and lost partner in each declared box.
for side,ids in roles.items():
    for key in ids:
        x,b,y,t,z=G[key]
        assert b==t==z==0
        if side in ('east','north'): x,y=W[0]-x,W[0]-y
        if side in ('south','north'): x,y=y,x
        y-=4*M
        assert U<=x<=4*M-U and U<=y<=7620-U
        assert key not in F and (key in B)==(key!=ids[1])
    assert [G[k] for k in ids if k in B]==[B[ids[0]],B[ids[2]]]
report={'wide':test(wide,A,{}),'nominal':test(W,G,old),
        'fixed':test(W,F,{}),'lower':test(W,B,{}),
        'roles':roles,'penetration':str(Q(380,M))}

d0,d1=Q('0.70710678'),Q('0.70710679')
assert 2*d0*d0<1<2*d1*d1
w=Q(W[0],M)
H=w-14
assert H==Q('1.905') and 11+7*d0>w>6+14*d1 and w>15
assert (11+7*d0-w)*2>Q('.08949')
# At X=0..4 and y=4..4+H, the other two panel exteriors are absent.
assert 4+4+H < w+14*d0 and 4-4 < 4*d0
# At y=4+H/2, max permitted x is the upper-left branch.
a=w-14*d0-4-H/2
g=4-4*d0+H/2
assert a < 4-4*d1+H/2 and g<Q('2.124073')
minimum=4*d0-H
assert 0<minimum<1 and 3*minimum-g>Q('.6462')
assert 226+4*2==234
report['section']={'band_height':str(H),'width_upper':str(g),
                   'chord_lower':str(minimum),'deficit_lower':str(3*minimum-g)}
guarded=w*Q('1.00000001')
report.update(ideal_target=str(w),hypothetical_guard_bound=str(guarded))
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        sides={row['n']:row['L'] for row in csv.DictReader(fp)
               if row['n'] in ('234','238')}
    gap=Q(sides['238'])-guarded
    assert Q(sides['234'])<w<Q(sides['238'])<11+7*d0 and gap>0
    assert Q('.001238')**2*238<gap*gap<Q('.001239')**2*238
    report.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(report,indent=2,sort_keys=True))
