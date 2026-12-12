"""Arithmetic for the Cartesian-host theorem, two exact witnesses and scalar check.
Positions are synthetic only. A number is (a+b*sqrt(2))/12.
"""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json,sys

def inc(x,y):return (x[0]+y[0],x[1]+y[1])
def sub(x,y):return (x[0]-y[0],x[1]-y[1])
def positive(x,y=(0,0)):
    a,b=sub(x,y)
    if a>=0 and b>=0:return True
    if a<0 and b<0:return False
    return (a*a>=2*b*b) if a>=0 else (2*b*b>=a*a)

def mag(x):return x if positive(x) else (-x[0],-x[1])

def check(k,word):
    step=6 if word==1 else 8
    W=(12*k,step)
    def x(i): return (6+12*i,6*min(i,1) if word==1 else 4*min(i,2))
    def y(j): return (6+12*j,step*min(j,1))
    cells=[(x(i),y(j),0) for i in range(k) for j in range(k)]
    cells+=([( (12,3),(12,3),1)] if word==1 else
            [((12,2),(12,4),1), ((24,6),(12,4),1)])
    assert len(set((a,b) for a,b,t in cells))==k*k+word
    for a,b,t in cells:
        radius=(0,6) if t else (6,0)
        assert all(positive(z,radius) for z in [a,b,sub(W,a),sub(W,b)])
    n=0
    for (x,y,t),(u,v,s) in combinations(cells,2):
        a,b=mag(sub(x,u)),mag(sub(y,v))
        if t+s==0:assert positive(a,(12,0)) or positive(b,(12,0))
        elif t+s==2:assert positive(inc(a,b),(0,12))
        else: assert positive(a,(6,6)) or positive(b,(6,6)) or positive(inc(a,b),(12,6))
        n+=1
    return dict(count=k*k+word,wall_tests=4*len(cells),pair_tests=n)

def main():
    # r < sqrt2 < R (all bounds for strict inequalities are rational).
    r,R,M=1414213562373095048,1414213562373095049,10**18
    assert r*r<2*M*M<R*R
    assert 2*(2*M-r)**2<M*M                # crossing diameter < 1
    assert 2*r>2*M                         # disjoint edges exceed budget
    assert 3*(r-M)>M                       # no three leaves
    assert (r-M//2)+(r-M)>M                # no external leaf in a pair
    assert 2*R<3*M and 3*R<4*r            # 1/sqrt2 < 2sqrt2/3 < 1
    reply={'controls':[check(2,1),check(3,1),check(3,2)]}
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):int(s.replace('.','')) for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        assert set(L)==set(range(1,1001))
        for t in (1,2):
            fractions=[L[k*k+t]-k*10**15 for k in range(1+t,32)]
            a=max(fractions)
            if t==1:assert 2*a*a<10**30
            else:assert 9*a*a<8*10**30
            reply[str(t)]=dict(scanned=len(fractions),max_fraction_in_1e15=a)
    print(json.dumps(reply,indent=2))
if __name__=='__main__':main()
