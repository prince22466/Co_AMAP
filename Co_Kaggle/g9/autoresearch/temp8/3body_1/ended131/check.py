"""One exact synthetic control; coordinates are (a + b/sqrt(2))/20000."""
from itertools import combinations
from pathlib import Path
from decimal import Decimal as D, getcontext
from hashlib import sha256
import csv, io, json
getcontext().prec=55
S=20000
W=238286
assert 10000*W==119143*S
A=[]
for i in range(1,11):
    for j in range(1,12-i):
        A.append((W-S*i+S//2,0,S*j-S//2,0,False))
assert len(A)==55
for i in range(1,10):
    for j in range(1,11-i):
        A.append((S*i-S//2,0,W-S*j+S//2,0,False))
assert len(A)==100
A.extend([(S//2,0,S//2,0,False),(W-S//2,0,W-S//2,0,False)])
for i in range(14):
    for j in range(2):
        A.append((W//2-S//4,(i-j-6)*S,W//2+S//4,(i+j-7)*S,True))
assert len(A)==130
def sign(a,b):
    if a<0:return -sign(-a,-b)
    if b>=0:return int(a+b>0)
    return int(2*a*a>b*b)-int(2*a*a<b*b)
def gap(t,u,i,j):
    x,X,y,Y,p=t
    a,A,b,B,q=u
    return sign((x-a)*i+(y-b)*j-(2-p-q)*(abs(i)+abs(j))*S//2,
                (X-A)*i+(Y-B)*j-(p+q)*max(abs(i),abs(j))*S)
def wall(t,i,j):
    x,X,y,Y,p=t
    return sign(W*int(i+j>0)-x*i-y*j-(not p)*S//2,-X*i-Y*j-p*S)
axes=((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))
# Each pair of the rectangular corridor controls moves affinely along
# the single common slide. The same SAT axis at both ends suffices.
SW={54,63,100,102,103}
NE={9,99,101,128,129}
fixed=set(range(130))-SW-NE
assert len(fixed)==120
def move(t,m):
    x,X,y,Y,p=t
    m*=p
    return (x+m*(W//2-S),X-7*m*S,y+m*(W//2-S),Y-7*m*S,p)
def local(t,sw):
    x,X,y,Y,p=t
    return t if sw else (W-y,-Y,W-x,-X,p)
def room(t):
    x,X,y,Y,p=t
    rad=0 if p else S//2
    assert sign(W-9*S-x-rad,-X-p*S)>=0
    assert sign(W-8*S-y-rad,-Y-p*S)>=0
T={m:[move(t,m) for t in A] for m in (-1,0,1)}
def check(ids):
    report=[]
    for m in T:
        for i in ids:
            t=T[m][i]
            assert min(wall(t,x,y) for x,y in axes[:4])>=0
            if i not in fixed:
                room(local(t,i in SW))
        counts=[0,0]
        for i,j in combinations(sorted(ids),2):
            k=max(gap(T[m][i],T[m][j],x,y) for x,y in axes)
            assert k>=0
            counts[k]+=1
            if m==0:
                assert any(min(gap(T[h][i],T[h][j],x,y) for h in (-1,1))>=0 for x,y in axes)
        report.append(counts)
    return dict(n=len(ids),touching_and_strict=report)
ctl={k:check(ids) for k,ids in [('held',fixed),('sw_only',fixed|SW),
    ('ne_only',fixed|NE),('both',set(range(130)))]}
# Signed interval enclosures for the common inner rectangle, with d=1/sqrt(2).
assert sign(W-2*S,-14*S)>0
assert sign(S*3444//1000-2*W+2*S,26*S)>0
assert sign(2*W-S*3444//1000-20*S,0)>0
assert sign(-S*1414//1000,2*S)>0
assert sign(S*1415//1000,-2*S)>0
# Conservative comparisons in thousandths.
assert 265**2*2<500**2
assert 179**2+236**2<500**2
assert 236**2+425**2<500**2
assert 2179*2*1414>5000*1000
assert 1414-765>500
# Rectangles in (x-1/2,y-1/2), in thousandths; groups are the colors.
parts={
    'origin':[(0,700,0,700)],
    'east':[(995,1150,0,250),(1150,1600,0,600),(1600,1915,0,340)],
    'north':[(0,500,700,1530),(500,715,845,1237),(715,797,940,1022)],
    'center':[(500,700,700,845),(700,995,0,940),(995,1150,250,750)],
    'high':[(0,294,2621,2915)]}
def d2(rs):
    return max(max(abs(x-X1),abs(X-x1))**2+max(abs(y-Y1),abs(Y-y1))**2
               for x,X,y,Y in rs for x1,X1,y1,Y1 in rs)
sizes={k:d2(rs) for k,rs in parts.items()}
assert max(sizes.values())<1000**2
# The low superset has a nonincreasing ceiling. Use the full left
# height for each closed slab (the previous slab handles jumps).
rs=sum([v for k,v in parts.items() if k!='high'],[])
edges=sorted({x for r in rs for x in r[:2]})
assert edges[0]==0 and edges[-1]==1915
for a,b in zip(edges,edges[1:]):
    top=(min(1530,1737-a) if a<995 else 750 if a<1150 else 600 if a<1600 else 340)
    high=0
    for lo,hi in sorted((y,Y) for x,X,y,Y in rs if x<=a and X>=b):
        assert lo<=high
        high=max(high,hi)
    assert high>=top
assert 2*5+len(fixed)==130

# Scalar context only, no pose file. If supplied, check its hash and the three values.
import sys
table={130:D('11.902430645982058'),131:D('11.949659588035882'),154:D('12.921100940761701')}
if len(sys.argv)>1:
    raw=Path(sys.argv[1]).read_bytes()
    assert sha256(raw).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    assert table=={int(n):D(w) for n,w in list(csv.reader(io.StringIO(raw.decode())))[1:] if int(n) in table}
def change(n):
    w=D(W)/S+int(n==154)
    return (table[n]-w)/D(n).sqrt()
print(json.dumps(dict(width=str(D(W)/S),controls=ctl,d2_in_millionths=sizes,
    baseline_scalar={n:str(v) for n,v in table.items()},control_change=str(change(130)),
    hypothetical_if_one_more=str(change(131)),hypothetical_with_frame=str(change(131)+change(154))),indent=2))
