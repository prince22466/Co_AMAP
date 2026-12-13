"""Generated controls only. All support tests in Z+Z/sqrt(2)."""
from itertools import product, combinations
import json

if not __debug__:
    raise RuntimeError("Enable assertions")

# Twice world coordinates (a,b) represent a+b*d, d=1/sqrt(2).
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def pos(x):
    a,b=x
    if a<0: return -pos((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if pos(x)>=0 else (-x[0],-x[1])
def sat(p,q):
    (x,y,(a,b)),(X,Y,(A,B))=p,q
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    return max(pos(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))

M=(13,18)
W=add(M,M)
flat,tilt=((1,0),(2,0)),((0,2),(0,2))
def place(i,flip):
    t=(2*i+1,0)
    return sub(W,t) if flip else t
tiles=[]
for i,j,e,f in product(range(12),range(12),range(2),range(2)):
    if i+j<12: tiles.append((place(i,e),place(j,f),flat))
assert len(tiles)==312
switch=[]
for i,j in product(range(-17,18,2),repeat=2):
    a=(add(M,(0,i-j)),add(M,(0,i+j)),tilt)
    if abs(i)==abs(j)==17:
        b=(M,place(0,i>0),flat) if i==j else (place(0,i>0),M,flat)
        switch.append((a,b))
    else:
        tiles.append(a)
assert len(tiles)==632 and len(switch)==4
for x,y,(a,_) in tiles+[t for pair in switch for t in pair]:
    assert all(pos(sub(z,a))>=0 for z in (x,y,sub(W,x),sub(W,y)))
# Reuse identical comparisons. Every choice inherits all common pairs.
def checks(pairs):
    n=k=0
    for p,q in pairs:
        g=sat(p,q)
        assert g>=0
        n+=1
        k+=g==0
    return n,k

n,k=checks(combinations(tiles,2))
counts=[]
for bits in product(range(2),repeat=4):
    ends=[pair[j] for pair,j in zip(switch,bits)]
    m,r=checks(product(tiles,ends))
    p,s=checks(combinations(ends,2))
    assert n+m+p==636*635//2
    counts.append(k+r+s)
# Exact scalar signs in the proof, with unscaled variables.
assert pos((-2,3))>0              # 3d>2
assert pos((1,-1))>0 and pos((-1,2))>0  # .5<d<1
assert pos(sub(M,(25,0)))>0 and pos(sub((26,0),M))>0
assert pos(sub((3,0),(12,-14)))>0  # twice corner depth < 3
# The apex's nearest old neighbor lies at depth h+2d, h=(13-18d)/2.
assert pos((10,-14))>0            # 2(h+2d-.5)>2
print(json.dumps(dict(width='13+18/sqrt(2)',count=636, controls=len(counts),
                contact_counts_in_binary_mask_order=counts,
                pair_checks_per_control=636*635//2, walls_per_control=4*636,
                held=312+16**2,side_cap=16,corner_cap=1,annulus_cap=68),
                sort_keys=True, indent=2))
