"""Exact integer Bernstein proof: two opposed six-stair banks, any refill."""
import json,sys,itertools,math,collections
from pathlib import Path
import numpy as np
from functools import lru_cache

# Endpoints in hundredths of a unit in the d=x-y coordinate.
EDGES=(26,122,238,334,463,560,700)
def strips():
    cuts=[-x for x in reversed(EDGES)]+list(EDGES)
    return list(zip(cuts,cuts[1:]))
def nodes(l,r):
    return [l,*[e for e in range(-600,601,200) if l<e<r],r]

class P(dict):
    # Sparse polynomials over Z in two variables, with small degrees.
    def __init__(self,x):
        super().__init__(x if isinstance(x,dict) else {(0,0):x})
    def __add__(self,y):
        c=P(self)
        for k,b in P(y).items():c[k]=c.get(k,0)+b
        return c
    __radd__=__add__
    def __neg__(self):return self*(-1)
    def __sub__(self,y):return self+(-y)
    def __rsub__(self,y):return (-self)+y
    def __mul__(self,y):
        c=collections.defaultdict(int);y=P(y)
        for (i,j),a in self.items():
            for (p,q),b in y.items(): c[i+p,j+q]+=a*b
        return P(dict(c))
    __rmul__=__mul__
    def bern(self):
        m,n=[max(x) for x in zip(*self)]
        t=np.zeros((m+1,n+1),dtype=object)
        for k,b in self.items(): t[k]=b
        return basis(m) @ t @ basis(n).T

@lru_cache(None)
def basis(n):
    from math import comb,lcm
    a=lcm(*(comb(n,j) for j in range(n+1)))
    return np.array([[a*comb(i,j)//comb(n,j) for j in range(n+1)] for i in range(n+1)],dtype=object)

def split(T):
    n=len(T)-1;L=T.copy();R=T.copy()
    for j in range(n+1):
        L[j]=T[0]*(1<<(n-j));R[n-j]=T[-1]*(1<<(n-j))
        T=T[:-1]+T[1:]
    return L,R
def certificate(T,stats,depth=0):
    if T.min()>=0:
        stats[depth]+=1
        return
    if depth>=24 or T[::len(T)-1,::T.shape[1]-1].min()<0:raise ValueError((depth,T.min()))
    for U in split(T):certificate(U.T,stats,depth+1)

def trig(x,sign):
    # tan(a/2)=sign*(5/12)*x covers [0,sqrt(2)-1] in magnitude.
    D=144+25*x*x;C=144-25*x*x;S=120*sign*x
    return C,S,D,C+sign*S,sign*C-S

def sectors():
    x,y=P({(1,0):1}),P({(0,1):1})
    for i,j in itertools.product((-1,1),repeat=2):
        if i!=j:yield i,j,i,trig(x,i),trig(y,j)
        else:
            yield i,j,i,trig(x,i),trig(x*y,j)
            yield i,j,-i,trig(x*y,i),trig(x,j)
def branches(d,T):
    # Each tuple is a candidate lower obstacle s*100: numerator, denominator.
    # Take the least of the candidates, hence BOTH inequalities must hold.
    C,S,D,Q,H=T
    if abs(d)>=600:yield abs(d)*D+100*Q,D
    else:
        r=d%200-100
        yield (700-abs(r))*D+100*Q,D
        if abs(r)<100:yield 700*Q+100*D-r*H,Q

def check():
    stats=collections.Counter();pairs=0;cells=0
    for i,j,k,A,B in sectors():
        c,s,g,_,_=A;h,t,f,_,_=B
        u=c+s;v=c-s
        R=c*h+s*t+k*(s*h-c*t)
        for l,r in strips():
            for d,e in itertools.product(nodes(l,r),repeat=2):
                pairs+=1
                K=(v*(d-e)-1600*u)*f+100*(g*f+R)
                for (p,q),(a,b) in itertools.product(branches(d,A),branches(-e,B)):
                    T=(u*f*(p*b+a*q)+K*q*b).bern()
                    cells+=1
                    try: certificate(T,stats)
                    except ValueError as ex:raise ValueError((i,j,k,l,r,d,e,ex)) from ex
    assert max(r-l for l,r in strips())**2<20000 # mu=0, strict slack
    return {'strict_box':'W < 8','banks':42,'strips_100':strips(),'angular_sectors':6,
            'sector_endpoint_pairs':pairs,'polynomials':cells,'bernstein_leaves':dict(sorted(stats.items())),
            'refill_at_most':len(strips()),'total_at_most':42+len(strips())}
if __name__=='__main__':
    report=json.dumps(check(),indent=2)+'\n'
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(report)
    print(report)

