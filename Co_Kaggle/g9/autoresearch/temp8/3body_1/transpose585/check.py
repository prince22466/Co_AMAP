"""Generated controls + an explicit 584-pair matching. No data or solver."""
from itertools import product, combinations
import json

if not __debug__:
    raise RuntimeError("Enable assertions")

# All physical coordinates times 2000, stored as a+b/sqrt(2).
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def pos(x):
    a,b=x
    if a<0: return -pos((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if pos(x)>=0 else (-x[0],-x[1])
def gaps(p,q):
    (x,y,(a,b)),(X,Y,(A,B))=p,q
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    return [sub(mag(d),s) for d,s in
            ((u,l),(v,l),(add(u,v),m),(sub(u,v),m))]

def plate(half, transpose=False, single=False):
    W=add(half,half)
    T={}
    def place(i,s):
        p=(2000*i+1000,0)
        return sub(W,p) if s else p
    for e,f in product(range(2),repeat=2):
        r=(23 if e!=f else 0) if single else (18 if (e!=f)^transpose else 6)
        for i,j in product(range(r),repeat=2):
            if i+j<r:
                T[e,f,i,j]=(place(i,e),place(j,f),((1000,0),(2000,0)))
    a,b=(33,1) if single else (25,8)
    for l,t in product(range(1-a,a,2),range(1-b,b,2)):
        u,v=(t,l) if transpose else (l,t)
        T['D',l,t]=(add(half,(0,1000*(u-v))),add(half,(0,1000*(u+v))),
                    ((0,2000),(0,2000)))
    assert len(T)==584+int(single)
    for x,y,(a,_) in T.values():
        assert min(pos(sub(z,a)) for z in (x,y,sub(W,x),sub(W,y)))>=0
    contacts=pairs=0
    for p,q in combinations(T.values(),2):
        s=max(map(pos,gaps(p,q)))
        assert s>=0
        contacts+=s==0
        pairs+=1
    return T,dict(count=len(T),pairs=pairs,contacts=contacts,walls=4*len(T))

A,ca=plate((24679,0))
B,cb=plate((24679,0),True)
_,full=plate((24000,1000),single=True)
seenA,seenB=set(),set()
counts={}
def pair(a,b,region):
    assert a not in seenA and b not in seenB
    # An interior intersection, not just contact, on all true normals.
    # Also verify a strict .001 margin after normalization.
    g=gaps(A[a],B[b])
    assert max(map(pos,g))<0, (a,b,g)
    for z,bump in zip(g,[(2,0)]*2+[(0,4)]*2):
        assert pos(add(z,bump))<0
    seenA.add(a)
    seenB.add(b)
    counts[region]=counts.get(region,0)+1

for key in A:
    if key[0]=='D': continue
    e,f,i,j=key
    if i+j<6:
        pair(key,key,'shared')
    elif i-j>=6:
        pair(key,(1-e,f,23-i,j),'flank')
    elif j-i>=6:
        pair(key,(e,1-f,i,23-j),'flank')

# Per wing, increasing signed transverse index in each rank. Each pair
# is (unsigned long index, signed slot); slot +/- h means +/- (h-1/2).
wing=[
[(12,-3),(12,-2),(12,-1),(12,2),(12,3)],
[(12,-4),(11,-3),(11,-1),(12,1),(11,3),(12,4)],
[(11,-4),(11,-2),(11,1),(11,2),(11,4)],
[(10,-4),(10,-2),(10,-1),(10,1),(10,2),(10,4)],
[(10,-3),(9,-2),(9,1),(9,2),(10,3)],
[(9,-4),(9,-3),(9,-1),(8,1),(9,3),(9,4)],
[(8,-3),(8,-2),(8,-1),(8,2),(8,3)],
[(8,-4),(7,-2),(7,-1),(7,1),(7,2),(8,4)],
[(7,-4),(7,-3),(6,1),(7,3),(7,4)],
[(6,-4),(6,-3),(6,-1),(6,2),(6,3),(6,4)],
[(5,-3),(6,-2),(5,-1),(5,1),(5,3)],
[(5,-4),(5,-2),(4,-1),(4,1),(5,2),(5,4)]]
for e,f in product(range(2),repeat=2):
    for k,row in enumerate(wing,6):
        assert len(row)==5+k%2
        for t,(l,h) in zip(range(1-len(row),len(row),2),row):
            i=(k+(2*f-1)*t)//2
            j=k-i
            assert (2*f-1)*(i-j)==t
            flat=(e,f,i,j)
            tilt=('D',(2*f-1)*2*l,2*h-(1 if h>0 else -1))
            if e!=f:
                pair(flat,tilt,'wing')
            else:
                pair(tilt,flat,'wing')
assert counts==dict(shared=84,flank=168,wing=264)

# (B u doubled, A u, A v doubled start, B v start, number);
# consecutive v positions at pitch one, then central reflection.
middle=[(1,0,-7,-3,4),(1,1,3,1,3),
        (3,1,-7,-3,5),(3,2,-7,-4,1),(3,2,3,2,3),
        (5,2,-5,-2,4),(5,3,-7,-4,2),(5,3,3,2,3),
        (7,3,-3,-1,3),(7,4,-7,-4,3),(7,4,3,2,3)]
for s in [-1,1]:
    for uB,uA,vA,vB,n in middle:
        for i in range(n):
            pair(('D',s*2*uA,s*(vA+2*i)),
                 ('D',s*2*(vB+i),s*uB),'middle')
assert seenA==set(A) and seenB==set(B) and counts['middle']==68
print(json.dumps(dict(width='24.679',A=ca,B=cb,
                 full_width='24+1/sqrt(2)',full=full,
                 union_upper=sum(counts.values()),matched=counts,
                 each_normalized_penetration_greater_than='.001'),
                 sort_keys=True, indent=2))
