"""Integer marker geometry and independent dual replay. No solver required."""
from math import isqrt
import itertools,json
from pathlib import Path
M=10**7
W=176930430 # 17.693043 outward
Z=9998000 # upright inscribed side
P=9997900 # probe pitch
R=6980000 # diamond guaranteed L1 radius
C=(W-Z)//2
B=C-8*P
assert C*2==W-Z and 0<B<P//2
breaks=sorted([k*P+t for k in range(-8,9)for t in [-B,0,B]])
L=len(breaks)-1
assert L==50 and all(breaks[i+3]-breaks[i]==P<Z for i in range(L-2))
def xy(n): # n/(2 sqrt(2)) rounded to nearest, no floating-point evaluation
    m=isqrt(n*n*M*M//8)
    if 2*n*n*M*M>(2*m+1)**2*4:m+=1
    assert 8*(2*m-1)**2<4*n*n*M*M<8*(2*m+1)**2
    return m if n>0 else -m
UV=[(u,v) for u in range(-11,12)for v in range(-23,24,2)if 2*abs(u)+abs(v)<=23] # v stands for twice true coordinate
D=[(xy(2*u+v),xy(2*u-v))for u,v in UV]
K=len(UV)
core={i for i,(u,v)in enumerate(UV) if abs(u)<=7 and abs(v)<=7}
holes={i for i,(u,v)in enumerate(UV) if abs(u)==4 and abs(v)==1}
assert len(core)==120 and holes=={63,64,223,224} and K==288
V=K+L*L
weights=[999 if i in core-holes else 1001 if i<K and i not in core else 1000 for i in range(V)]
def clash(d,i,j):
    # Every center in this cell has its z-square interior intersecting diamond d.
    x,y=D[d]
    return (max(0,x-breaks[i]-Z//2,breaks[i+1]-x-Z//2)
           +max(0,y-breaks[j]-Z//2,breaks[j+1]-y-Z//2))<R
def clique(i,j,d):
    assert 0<=i<=L-3 and 0<=j<=L-3 and -1<=d<K
    nodes=[]if d<0 else[d]
    for x in range(i,i+3):
        for y in range(j,j+3):
            if d<0 or clash(d,x,y):nodes.append(K+x*L+y)
    return nodes
def sym():
    index={p:i for i,p in enumerate(D)}
    assert len(index)==K
    images=[]
    for t in range(4):
        m=[]
        for x,y in D:
            if t&1:x,y=y,x
            if t&2:x,y=-x,-y
            m.append(index[x,y])
        for i in range(L*L):
            x,y=divmod(i,L)
            if t&1:x,y=y,x
            if t&2:x,y=L-1-x,L-1-y
            m.append(K+x*L+y)
        assert sorted(m)==list(range(V)) and all(weights[i]==weights[q]for i,q in enumerate(m))
        images.append(m)
    return images
images=sym()
def dual(data):
    denom=data['denom']
    assert isinstance(denom,int) and denom>0
    cover=[0]*V
    total=0
    for i,j,d,q in data['cliques']:
        assert isinstance(q,int) and q>0
        ids=clique(i,j,d)
        for t,m in enumerate(images):
            # Also check every transformed inequality against the original unquotiented geometry.
            x,y=(j,i)if t&1 else(i,j)
            if t&2:x,y=L-3-x,L-3-y
            a=clique(x,y,-1 if d<0 else m[d])
            assert sorted(m[i]for i in ids)==sorted(a)
            for u in a:cover[u]+=q
            total+=q
    slack=min(v*1000-4*denom*w for v,w in zip(cover,weights))
    assert slack>=0
    assert total*1000<293885*4*denom
    return dict(vars=V,slots=K,cells=L*L,terms=len(data['cliques'])*4,
                numerator=total,denominator=4*denom,min_slack=slack)
