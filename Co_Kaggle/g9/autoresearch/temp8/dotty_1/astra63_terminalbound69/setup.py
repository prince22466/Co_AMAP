from pathlib import Path
from fractions import Fraction as F
import csv,sys,hashlib,json,functools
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

def inside(x,m,M):return big(x,m)and sm(x,M)
import numpy as np

pin='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==pin
P={}
L=pt('8.820535407497')
with file.open()as f:
    for row in csv.DictReader(f):
        if row['n']!='86':continue
        i=int(row['square_id'])
        x=rat(row['x'])+pt('5.840267703748375')
        y=rat(row['y'])+pt('3.6402677037483735')
        t=rat(row['angle'])
        if big(abs(t),'.8'):t=t-pi2 if big(t,0)else t+pi2
        h=H(t)
        if all(big(z,'-.00000000001') for z in [x-h,y-h,L-1-x-h,L-y-h]):P[i]=(x,y,t)
assert len(P)==60

M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K # error < 1 / M
    return x
def floor(z):return z.l*M//K
def normal(t):
    if sm(t,-1):c,s=cs(t+pi2);c,s=s,-c
    elif big(t,1):c,s=cs(t-pi2);c,s=-s,c
    else:c,s=cs(t)
    return rnd(c),rnd(s)
def rad(t1,t2):
    z=abs(t1-t2)
    if big(z,'.9'):z=z-pi2
    return H(z)
def dotUpper(x,y,c,s,drift):
    return abs(c*x+s*y)+(abs(c)+abs(s))*drift+22*M
def pts():
    # [.5, W-.5] with W<=8.82720; round the last box outwards.
    n=(7827200+step-1)//step
    z=500000+step//2+step*np.arange(n,dtype=np.int64)
    assert int(z[-1])+step//2>=8327200 and int(z[-1])<8500000
    return np.repeat(z,n),np.tile(z,n)
def rows(P,held):
    out=[]
    for i in held:
        x,y,a=P[i];c,s=normal(a)
        assert inside(x,0,9)and inside(y,0,9)
        out.append((rnd(x),rnd(y),a,c,s))
    return out
def disk(P,held):
    x,y=pts()
    for px,py,a,c,s in rows(P,held):
        u=x-px;v=y-py
        d0=(dotUpper(u,v,c,s,r+step//2)//M+1)
        d1=(dotUpper(u,v,-s,c,r+step//2)//M+1)
        m=np.maximum(d0-floor(la/2),0)**2+np.maximum(d1-floor(la/2),0)**2>=250000000000
        x=x[m];y=y[m]
    return x,y


step=12500;r=500
la=pt('.9995')
assert sm(la*2*H(pt('.0005')),1)
def setup(ids,degree=64):
    options=[i for i in P if i not in ids]
    XY=disk(P,options)
    x,y=XY
    cut=2350000+(1000000 if 48 in ids else 0)
    assert cut==3350000 and len(options)==56
    mini=[int(x[y>=j-step//2].min())-step//2 for j in [500000,cut,cut+490000]]
    assert mini[0]>=6150000 and mini[1]>=7937500 and mini[2]>=8312500
    # In the upper shaft, one initial transition then four tight disk pitches.
    assert 900000**2+(8327200-7937500)**2<10**12
    assert 4250000>=cut+490000
    assert (8327200-8312500)*2+M==1029400
    assert 971000*1029400<10**12
    assert 985500*2==M+971000
    assert 999890**2+(8327200-8312500)**2<10**12
    assert cut+985500+4*999890>8327200
    assert 8327200-7937500<971000//2
    sec=degree
    B=[pi2*k/sec for k in range(-sec//2,sec//2)]
    mu=pt(1)/(2*H(pi2/(sec*2)))
    out=[str(sec)+' '+str(len(options))]
    # All constants written in integer microunits. 24 microunits outward.
    for a in B:
        out.append('%d %d %d'%(*normal(a),floor(mu*H(a))-2))
    out.append(' '.join(str(floor(mu*(pt('.5')+H(pi2*k/sec)))-24) for k in range(sec//2+1)))
    for i in options:
        xx,yy,t=P[i]
        out.append('%d %d %d %d %d'%(rnd(xx),rnd(yy),*normal(t),r))
        out.append(' '.join('%d %d'%(floor(la/2+mu*rad(t,a))-24,floor(mu/2+la*rad(t,a))-24) for a in B))
    return '\n'.join(out)+'\n',dict(free_min_x_1e6=mini,center_grid_survivors=len(x),retained=options)

