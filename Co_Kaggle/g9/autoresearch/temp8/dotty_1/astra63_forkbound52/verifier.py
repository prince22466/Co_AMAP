from pathlib import Path
from fractions import Fraction as F
import csv,functools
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
def big(a,b):return pt(a).l>pt(b).h
def sm(a,b):return pt(a).h<pt(b).l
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
    x,y=rnd(c),rnd(s)
    assert max(abs(p*M-q*K)for t,q in ((c,x),(s,y))for p in (t.l,t.h)) < 51*K//100
    return x,y
free=[16,43,23,24,25,26]
def poses(opposite):
    with open('submissions/submission_13.csv')as f:
        rows=[t for t in csv.DictReader(f)if t['n']=='50']
        assert [int(r['square_id'])for r in rows]==list(range(50))
    C=pt('7.702101')
    h=rat(F(53,14))
    out=[(rat(t['x']),rat(t['y']),rat(t['angle']))for t in rows]
    assert [i for i,(x,y,a)in enumerate(out)if big(a,'.6')]==list(range(17,27))+list(range(44,50))
    assert all(big(abs(x),'.2') and big(abs(y),'.2')for x,y,a in out)
    for i,(x,y,a)in enumerate(out):
        if i>=44:
            X,Y,t=out[i-27]
            out[i]=(C-Y,C-X,-t)if opposite else(C-X,C-Y,t)
        elif big(a,'.6'):out[i]=h+x,h+y,a
        else:out[i]=(h if x.h<0 else C-h)+x,(h if y.h<0 else C-h)+y,a
    return out
def table(Q,paid,guard=4000,turn=4000):
    n=64
    ids=[j for j in range(len(Q))if j not in paid]
    angles=[pi2*k/n for k in range(-n//2,n//2)]
    radfree=pi2/(2*n)
    assert sm(radfree,'.012272')
    def r(a,d):
        z=abs(a)
        if z.h>pi2.l//2:z=abs(pi2-z)
        assert z.h<=pi2.h//2+100
        return pt('.5')+H(I(max(0,(z-d).l)))
    dr=rat(F(turn,M))
    out=[f'{n} {len(ids)}']
    for a in angles:
        out.append('%d %d %d'%(*normal(a),floor(H(I(max(0,(abs(a)-radfree).l))))-5))
    for j in ids:
        x,y,t=Q[j]
        assert sm(abs(t),'.8') and sm(max((abs(x),abs(y)),key=lambda z:z.h),'15')
        out.append('%d %d %d %d %d %d'%(rnd(x),rnd(y),*normal(t),guard,turn))
        out.append(' '.join('%d %d'%(floor(r(t-a,dr+radfree))-48,floor(r(t-a,dr+radfree))-48) for a in angles))
    return '\n'.join(out)+'\n'



def endpoints():
    n=64
    ends=[pi2*(k*2-n-1)/(2*n)for k in range(n)]
    out=['%d %d'%normal(t)for t in ends]
    for j in range(33):out.append(str(floor(pt('.5')+H(pi2*j/n))-90))
    return ' '.join(out)+' '

