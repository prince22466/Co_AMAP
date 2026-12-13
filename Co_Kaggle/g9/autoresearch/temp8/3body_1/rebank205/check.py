"""Exact controls and the six-line capacity test. No input geometry."""
from itertools import product, combinations
import json
if not __debug__: raise RuntimeError("Enable assertions")

# All lengths (a+b/sqrt(2))/1000.
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def sign(x):
    a,b=x
    if a<0: return -sign((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if sign(x)>=0 else (-x[0],-x[1])
def check(wide):
    half=(6000,2000) if wide else (7407,0)
    W=add(half,half)
    def inward(i,f):
        z=(1000*i+500,0)
        return sub(W,z) if f else z
    parts=[]
    for r,(fx,fy) in zip((3,11,11,2) if wide else (3,9,10,2), product((0,1),repeat=2)):
        for i,j in product(range(r),repeat=2):
            if i+j<r:
                parts.append((inward(i,fx),inward(j,fy),(500,0),(1000,0)))
    held=len(parts)
    assert held==(141 if wide else 109)
    outside=[]
    for i,j in product(range(16),range(4 if wide else 6)):
        u,v=1000*i-7500,1000*j-(1500 if wide else 2500)
        x=add(half,(250 if wide else 0,u-v))
        y=add(half,(250 if wide else 500,u+v))
        if min(sign(sub(q,(0,1000))) for q in (x,y,sub(W,x),sub(W,y)))<0:
            outside.append((i,j))
        else:
            parts.append((x,y,(0,1000),(0,1000)))
    assert outside==([] if wide else [(0,5),(14,5),(15,0),(15,4),(15,5)])
    for x,y,a,_ in parts:
        assert all(sign(sub(q,a))>=0 for q in (x,y,sub(W,x),sub(W,y)))
    pairs=0
    for (x,y,a,b),(X,Y,A,B) in combinations(parts,2):
        l,m=add(a,A),add(b,B)
        U,V=sub(x,X),sub(y,Y)
        assert any(sign(sub(mag(g),h))>=0 for g,h in
                   ((U,l),(V,l),(add(U,V),m),(sub(U,V),m)))
        pairs+=1
    n=len(parts)
    assert n==(205 if wide else 200) and pairs==n*(n-1)//2
    return dict(count=n, bank=held, pairs=pairs, walls=n*4, outside=outside)
assert sign(sub((500,-4814),(-2905,0)))>0
assert sign(sub((3612,0),(-500,5814)))>0
lines=[-1920+999*i for i in range(6)]
assert lines[0]+2905<1000 and 3612-lines[-1]<1000
for v in lines:
    def limits(tips,cut):
        return [(-abs(v),14814)]+[add((0,14814-cut),mag((v,-1000*j))) for j in tips]
    # At least one exact upper bound lies below the conservative cutoff.
    assert any(sign(sub(add(a,b),(16710 if v!=lines[-1] else 14810,0)))<0
               for a,b in product(limits([-2,0,2],4000),limits([-1,1],3000)))
assert 109+5*16+14==203
print(json.dumps(dict(wide=check(True),narrow=check(False),line_milliv=lines,
    line_caps=[16,16,16,16,16,14],scoped_cap=203),indent=2,sort_keys=True))
