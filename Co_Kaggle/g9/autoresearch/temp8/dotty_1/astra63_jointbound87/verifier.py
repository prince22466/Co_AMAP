from pathlib import Path
from fractions import Fraction as F
import csv,sys,hashlib,json,math,functools
K=10**24
def scalar(t):
    if isinstance(t,int): return t*K
    n=F(str(t))*K
    assert n.denominator==1
    return n.numerator
class I:
    __slots__=('l','h')
    def __init__(self,l,h=None):
        self.l=l; self.h=h if h is not None else l
        assert self.l<=self.h
    def __neg__(self):return I(-self.h,-self.l)
    def __add__(self,a):
        a=pt(a);return I(self.l+a.l,self.h+a.h)
    __radd__=__add__
    def __sub__(self,a):return self+-pt(a)
    def __rsub__(self,a):return pt(a)+-self
    def __mul__(self,a):
        a=pt(a);v=(self.l*a.l,self.l*a.h,self.h*a.l,self.h*a.h)
        return I(min(v)//K,-(-max(v)//K))
    __rmul__=__mul__
    def __truediv__(self,a):
        a=pt(a);assert a.l>0
        return self*I(K*K//a.h,-(-K*K//a.l))
    def __rtruediv__(self,a):return pt(a)/self
    def __abs__(self):
        if self.l>=0:return self
        if self.h<=0:return -self
        return I(0,max(-self.l,self.h))
    def __repr__(self):return f'[{self.l/K:.12f}, {self.h/K:.12f}]'
def pt(a):return a if isinstance(a,I)else I(scalar(a))
def span(l,h):return I(scalar(l),scalar(h))
def hi(a,b):return I(max(pt(a).l,pt(b).l),max(pt(a).h,pt(b).h))
def big(a,b):return pt(a).l>pt(b).h
def sm(a,b):return pt(a).h<pt(b).l
def step(l,h,d):
    for x in range(scalar(l),scalar(h),scalar(d)):yield I(x,min(x+scalar(d),scalar(h)))
@functools.lru_cache(None)
def trig(x):
    # cos through degree 24 and sin through 25 on [-1,1].
    # Each first omitted term < 1 / 26! < 1/K.
    assert -K<=x<=K
    if x==0:return pt(1),pt(0)
    a=I(x); z=a*a; C=S=pt(1)
    for k in range(12,0,-1):
        C=1-z*C/((2*k)*(2*k-1)); S=1-z*S/((2*k)*(2*k+1))
    err=I(-1,1)
    return C+err,a*S+err
def cs(a):
    a=pt(a);m=abs(a)
    if m.h>K:
        assert m.h<scalar('1.5')
        c,s=cs(a/2);return c*c-s*s,2*s*c
    return I(trig(m.h)[0].l,trig(m.l)[0].h),I(trig(a.l)[1].l,trig(a.h)[1].h)
def H(a):c,s=cs(a);return (c+abs(s))/2
def Q(a):c,s=cs(a);return (c-abs(s))/2
def vec(a,vertical=0):
    c,s=cs(a);return (-s,c)if vertical else (c,s)
def dot(e,p):return e[0]*p[0]+e[1]*p[1]
def diff(x,y):return x[0]-y[0],x[1]-y[1]
def rat(t):
    f=F(t)*K;return I(f.numerator//f.denominator,-(-f.numerator//f.denominator))



# Certify a bracket for pi/2: alternating atan via Machin's identity.
def atan(q):
    z=sum((F((-1)**k,q**(2*k+1)*(2*k+1)) for k in range(24)),F(0))
    return rat(z)+I(0,rat(F(1,49*q**49)).h)
pi2=8*atan(5)-2*atan(239)
assert sm(abs(pi2-pt("1.570796326794896619231322")),".000000000000000000000015")

M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def floor(z):return z.l*M//K
def normal(t):
    c,s=cs(t)
    return rnd(c),rnd(s)
def rad(t1,t2):
    z=abs(t1-t2)
    if big(z,'.9'):z=z-pi2
    return H(z)
def setup():
    pin='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    file=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
    assert hashlib.sha256(file.read_bytes()).hexdigest()==pin
    C=pt('9.833809');W0=pt('9.8205354074967484')
    with file.open()as f:
        raw=[tuple(row[k]for k in('x','y','angle'))for row in csv.DictReader(f)if row['n']=='86']
    assert len(raw)==86
    Q=[]
    high=[*range(28,62),73,75,77,79,81]
    for i,(x,y,a)in enumerate(raw):
        Q.append((rat(x)+pt('5.840267703748375')+(C-W0 if i in high+[67,83,85,84] else 0),rat(y)+pt('4.640267703748374')+(C-W0 if i in high+[62,63,64,65,66,68,69] else 0),rat(a)))
    Q.append((pt('3.5'),pt('3.5'),pt(0)))
    return Q
Q=setup()
paid=[17,70,71,72,73,74,75,21,24,76,78,79,77]
def table(extras=[],guard=100,menu=False):
    ids=[j for j in range(len(Q))if j not in paid+extras]
    n=64
    angles=[pi2*k/n for k in range(-n//2,n//2)]
    free=pt(1)/(2*H(pi2/(2*n)))
    if menu:
        angles=[pt(0),Q[5][2],-Q[5][2],Q[21][2],-Q[21][2],pi2/2]+[pt(0)]*58
        free=pt(1)/(2*H(pt('.001')))
    held=pt(1)/(2*H(rat(F(guard,M))))
    out=[f'{n} {len(ids)}']
    for a in angles:
        out.append('%d %d %d'%(*normal(a),floor(free*H(a))-2))
    out.append(' '.join(str(floor(free*(pt('.5')+H(pi2*k/n)))-32) for k in range(n//2+1)))
    for j in ids:
        x,y,t=Q[j]
        assert sm(abs(t),'.8') and sm(max((abs(x),abs(y)),key=lambda z:z.h),'11')
        out.append('%d %d %d %d %d'%(rnd(x),rnd(y),*normal(t),guard))
        out.append(' '.join('%d %d'%(floor(held/2+free*rad(t,a))-32,floor(free/2+held*rad(t,a))-32) for a in angles))
    return '\n'.join(out)+'\n'

