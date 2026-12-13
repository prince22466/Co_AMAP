import numpy as np, collections, math,itertools,sys
from pathlib import Path
prev=Path(__file__).resolve().parent.parent/'astra63_offbound190'
sys.path.insert(0,str(prev))
from replay import pricegrid,patterns
import json
N=10**9
G=[pricegrid(json.loads((prev/(name+'.json')).read_text()))[2] for name in ['seed']]
P=sorted(set(t for g in patterns()for t in g))
def cheap(P,W,t):
    price=np.where(W>=0,W,0)
    for k,S in enumerate(P):
        x,y=zip(*S)
        x0=min(x);y0=min(y);r=139-max(x)+x0;s=139-max(y)+y0
        T=np.zeros((r,s),dtype=np.int64)
        for i,j in S:
            T+=price[i-x0:i-x0+r,j-y0:j-y0+s]
        active=(np.arange(r)[:,None]-x0+np.arange(s)[None,:]-y0)%2==0
        ii,jj=np.where((T<=t)&active)
        for i,j in zip(ii,jj):
            yield int(T[i,j]), k,i-69-x0,j-69-y0
def canon(Z):
    return min(tuple(sorted((a*x,b*y) if not rev else (b*y,a*x)for x,y in Z))for a,b,rev in itertools.product([-1,1],[-1,1],[0,1]))

def norm(S):
 S=list(S);u,v=min(S);return tuple(sorted((x-u,y-v)for x,y in S))
def bysize():
 s=set()
 for p in P:
    for a,b,o in itertools.product([-1,1],[-1,1],[0,1]):
         s.add(norm(((b*y,a*x)if o else (a*x,b*y))for x,y in p))
 return sorted(s,key=lambda g:(len(g),g))
def minimal(C):
    seen=[];sta=collections.Counter()
    for c in C:
        cs=set(c)
        found=False
        for z in seen:
            if len(z)==len(c):break
            for i,j in c[:len(c)-len(z)+1]:
                if all((x+i,y+j)in cs for x,y in z):found=True;break
            if found:break
        if not found:seen.append(c);sta[len(c)]+=1
    assert len(seen)==265 and len(C)==3546;return seen
def cheapE(P):
    T=(G[0].sum()-186*N)//4
    E=set()
    for c,k,i,j in cheap(P,G[0],T):
        Z=canon([(int(x+i),int(y+j))for x,y in P[k]])
        E.add(Z)
    F=[set(z)for z in E]
    return sorted(s for s in E if not any(t<set(s)for t in F if len(t)<len(s)))
def menushape():
 S=set()
 for c,d,h,sz in [(1,0,10,2),(4,3,50,50),(4,-3,50,50)]:
    # v_lower can be reduced to zero by checkerboard translations;
    # then u_lower reduces modulo 2 det(B).
    for off in range(sz):
        # center the transformed windows to keep support enumeration compact
        r=(off-h//2);b=0
        Z=[(x,y)for x in range(-19,20)for y in range(-19,20)if (x+y)%2==0
           and r<=c*x+d*y<r+h and b<=c*y-d*x<b+h]
        assert len(Z)==50
        S.add(norm(Z))
 Z=[(u+v,u-v)for u in range(7)for v in range(7)]
 S.add(norm(Z))
 return sorted(S)
def seeds():
    L=[]
    for a,b,t in itertools.product((-1,1),repeat=3):
        L.append(tuple((x+46*a,y+46*b)for x in range(-7,8)for y in range(-7,8)if (x+y)%2==0 and max(abs(3*x+t*y),abs(3*y-t*x))<=14))
    return L
def prepare():
    M=minimal(bysize())
    U=menushape()
    assert len(U)==103 and [len(t) for t in U].count(49)==1
    E=cheapE(M);assert len(E)==142;return M,U,E

