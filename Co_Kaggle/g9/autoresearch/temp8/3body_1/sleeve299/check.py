"""One fixed control and two algebraic sleeve checks. Standard library only."""
import csv, sys, json, hashlib
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

assert __debug__
# All fields live in (a+b/sqrt(2))/2000.
def sg(a,b):
    if b<0: return -sg(-a,-b)
    z=a+b if a>=0 else b*b-2*a*a
    return (z>0)-(z<0)
M=2000
W=35564
C=(W+M)//2
T=1000
assert W==2*C-M and C==18782
def edge(i,right):
    return W-M*i-T if right else M*(1+i)+T
banks=[(edge(i,right),0,edge(j,top),0,0)
       for right in [0,1] for top in [0,1]
       for i in range(8) for j in range(8-i)]
core=[(C,M*(i-j),C,M*(i+j),1)
      for i in range(-5,6) for j in range(-5,6)]
west=[(T,0,j*M+T,0,0) for j in range(17)]
south=[(i*M+T,0,T,0,0) for i in range(1,17)]
group=core+banks+west+south
assert len(group)==len(set(group))==298
walls=[sg(val-(0 if z else T),k-(M if z else 0))
       for x,b,y,t,z in group for val,k in [(x,b),(W-x,-b),(y,t),(W-y,-t)]]
assert len(walls)==1192 and min(walls)==0
touch=pairs=0
for (x,b,y,t,z),(u,e,v,f,h) in combinations(group,2):
    levels=[]
    for p,q in ((1,0),(0,1),(1,1),(1,-1)):
        a=p*(x-u)+q*(y-v)
        k=p*(b-e)+q*(t-f)
        if sg(a,k)<0:a,k=-a,-k
        levels.append(sg(a-(2-z-h)*T*(abs(p)+abs(q)),k-(z+h)*M))
    assert max(levels)>=0
    touch+=max(levels)==0
    pairs+=1
assert pairs==44253

w=Q(W,M)
H=w-17
# d=1/sqrt(2)
dlo,dhi=Q(70710678,10**8),Q(70710679,10**8)
assert 2*dlo*dlo<1<2*dhi*dhi
rlo,rhi=11*dlo,11*dhi
assert 0<H+7-rhi<H+7-rlo<Q('.004')
kinds=[]
for i in range(17):
    for j in range(17):
        L=abs(i-Q(17,2))+abs(j-Q(17,2))
        if L<=7:
            assert L+1-H<rlo
            kinds.append('core')
        else:
            assert L-1+H>rhi
            if min(i,j)==0:
                kinds.append('outside')
            else:
                x,y=min(i-1,16-i),min(j-1,16-j)
                assert 0<=x<8 and 0<=y<8 and x+y<8
                kinds.append('corner')
labels={s:kinds.count(s) for s in set(kinds)}
assert labels==dict(core=112,outside=33,corner=144)

def limits(e):
    # All endpoints are outward rational bounds, no sampled fit.
    assert 8+H/2+1>16+H-rlo
    b=16+H-rlo-Q('.5')-8
    assert 0<b<Q('.504')
    distance=max(H/2,b/2)+2*e
    assert distance<Q('.5')
    # The corner, the recess and the two long faces.
    assert 2*(Q('.30')+e)**2<Q('.25')
    assert (Q('.30')+e)**2+(H/2+e)**2<Q('.25')
    assert (Q('.495')+e)**2+e*e<Q('.25')
    p,f=Q('.979'),Q('.99998')
    assert p*p+Q('.2')**2<1 and f*f+Q('.005')**2<1
    assert max(Q('.5'),H)<p
    assert 14*f+3*p>w-1
    upper=w-Q('.5')-13*f-3*p
    assert upper<Q('1.346')
    assert Q('.846')**2+Q('.5')**2<1
    assert Q('.846')*Q('1.01')<1
    return dict(max_anchor_error=str(e),core_disk_distance_upper=str(distance),
                first_of_17_upper=str(upper),span_needed_for_18=str(14*f+3*p))

out=dict(n=len(group),side=str(w),touching_pairs=touch,pair_checks=pairs,
         wall_checks=len(walls),wall_contacts=walls.count(0),
         marker_labels=labels,exact_mount=limits(Q(0)),moving_mount=limits(Q('.004')))
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        sides={r['n']:r['L'] for r in csv.DictReader(fp)
               if r['n'] in ('298','299')}
    assert Q(sides['298'])<w<w*Q('1.00000001')<Q(sides['299'])
    out.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(out,indent=2,sort_keys=True))
