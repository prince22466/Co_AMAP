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


from math import isqrt
from collections import Counter
M=10**6
z=isqrt(2*K*K)
R=I(z,z+1)
C=pt('8.651848')
W=8651855
def mainchecks():
    # Physical subtiles may move independently, even after panel motion.
    assert sm((pt('.499')+pt('.0005'))*pt('1.0005'),'.5')
    assert sm(pt('.004')*pt('.708')+R*pt('.001'),'.005')
    assert sm(R*pt('.001'),'.002')
    assert sm(pt('.707'),R/2)and sm(R/2,'.708')
    # Directions in the sum/difference frame differ by up to 3 degrees.
    c,s=cs(pi2/30)
    assert big(c,'.99862') and sm(s,'.05236')
    assert big(R*pt('4.99')-s/c,7)
    assert big(R*(pt('2.99')*c-pt('4.99')*s),3)
    assert big(R*(pt('2.99')*c+pt('4.99')*s)-4-10*s,0)
    assert big(R*(pt('1.99')*c-pt('4.99')*s)+pt('.68'),3)
    assert big(pt('.66'),rat(F(W,M))-8)
    # Centered 40+1 saturation.
    assert sm(pt('1.36')+pt('2.42')*s,'1.495')
    assert sm(pt('.86')+pt('2.42')*s,'.995')
    assert sm(pt('2.42')+pt('1.36')*s,'2.495')
    T=rat(F(W,M))-1
    assert big(pt('2.34')+pt('2.40')+R/2,T/R)
    d=pt('2.40')+R/2-pt('.16')
    assert sm(T-R*d,'3.5')
    # Straight staggered fixture near (-1.04,0),(1.55,0).
    one=pi2/90
    assert sm(pt('1.39')+pt('2.41')*one,'1.495')
    assert sm(pt('.90')+pt('2.41')*one,'.995')
    assert sm(pt('2.41')+pt('1.39')*one,'2.495')
    assert sm(pt('.26')*pt('.26')+pt('.20')*pt('.20'),'.25')
    assert sm(T-R*pt('2.6'),4)
    # Nested linked subrectangles.
    assert sm((pt('1.486')+pt('.003'))+(pt('2.486')+pt('.003'))*pt('.002'),'1.495')
    assert sm((pt('.986')+pt('.003'))+(pt('2.486')+pt('.003'))*pt('.002'),'.995')
    assert sm((pt('2.486')+pt('.003'))+(pt('1.486')+pt('.003'))*pt('.002'),'2.495')
    return dict(angle_degrees=3,rank_overlap_lower=(R*pt('4.99')-s/c).l,centered_slack_upper=(T-R*d-3).h,scale=K)
def angleframe(u,v,t):
    c,s=cs(t)
    return (C/2+(u+v)/R,C/2+(u-v)/R,(c+s)/R,(c-s)/R)
def block(arm):
    if arm=='linked':
        a=pi2/pt('112.5');d=-pi2/225
        b=(C-6)/R
        c,s=cs(a);k,l=cs(d)
        return [(pt('-1.04'),b-pt('2.5')/c-pt('1.04')*s/c,a),
                (pt('1.55'),b+pt('1.55')-pt('3.5')*k-pt('1.5')*l,d)]
    if arm=='straight':
        return [(pt('-1.04'),pt(0),pi2/pt('112.5')),(pt('1.55'),pt(0),-pi2/225)]
    assert arm=='intact'
    return [(pt(-1),pt(0),pt(0)),(pt('1.5'),pt(0),pt(0))]
def inset():
    return [(*angleframe(*Q),pt('1.486')-j*pt('.5'),pt('2.486'))for j,Q in enumerate(block('linked'))]
def floor_m(t):return t.l*M//K
def ceil_m(t):return -floor_m(-t)
def slice_x(q,h):
    X,Y,c,s,m,n=q
    D=rat(F(h,M))-Y
    # (c,s), (s,-c) with c,s>0 are the slab normals.
    assert big(s,0) and big(c,0)
    L=max(ceil_m(X+(-m-s*D)/c),ceil_m(X+(-n+c*D)/s))
    H=min(floor_m(X+(m-s*D)/c),floor_m(X+(n+c*D)/s))
    return [(L,H)]if L<H else []
def family(offsets):
    heights=[j*(M-100)+t for j,t in enumerate(offsets)]
    assert heights[0]<M and W-heights[-1]<M
    assert all(0<b-a<M for a,b in zip(heights,heights[1:]))
    bars=[];rows=[]
    for y in heights:
        ends=sorted([(0,0),(W,W)]+sum((slice_x(q,y) for q in inset()),[]))
        assert all(r<=l for (_,r),(l,_)in zip(ends,ends[1:]))
        ranks=[]
        for (_,l),(r,_)in zip(ends,ends[1:]):
            k=(r-l)//M
            ranks.append(k)
            for i in range(k):
                a=r-(k-i)*M;b=l+(i+1)*M
                assert a<b
                bars.append((a,b,y))
        rows.append(dict(y=y,ranks=ranks,count=sum(ranks)))
    assert len(bars)==39
    return bars,rows
def obstacle(q):
    X,Y,c,s,m,n=q
    # Enclose affine UV projections for every box corner. Coefficients
    # are multiplied by K, centers by M. No float arithmetic.
    return (c,s,-(X*c+Y*s)*M,(Y*c-X*s)*M,m.l*M,n.l*M)
def far(p,q,k,u,v):
    # upper bound on |p*x+q*y+k| over x in u, y in v
    x=[a*b for a in (p.l,p.h)for b in u]
    y=[a*b for a in (q.l,q.h)for b in v]
    return max(abs(k.l+min(x)+min(y)),abs(k.h+max(x)+max(y)))
def cover(bars):
    Q=[obstacle(q)for q in inset()]
    stats=Counter()
    def proof(l,r,b,t,depth):
        stats['nodes']+=1
        stats['max_depth']=max(depth,stats['max_depth'])
        for a,z,y in bars:
            if max(0,a-l,r-z)**2+max(abs(t-y),abs(b-y))**2<(M//2)**2:
                stats['line']+=1
                return
        for c,s,k,h,m,n in Q:
            dx=max(0,far(c,s,k,(l,r),(b,t))-m)
            dy=max(0,far(s,-c,h,(l,r),(b,t))-n)
            if dx*dx+dy*dy<(K*M//2)**2:
                stats['slab']+=1
                return
        assert r-l>1 and t-b>1, (l,r,b,t)
        x=(l+r)//2;y=(b+t)//2
        for i,j in ((l,x),(x,r)):
            for u,v in ((b,y),(y,t)):
                proof(i,j,u,v,depth+1)
    proof(M//2,W-M//2,M//2,W-M//2,0)
    return dict(stats)
def certificate():
    checks=mainchecks()
    a,x=family([995000]*6+[846000]*2)
    b,y=family([654000]*8)
    return dict(constants=checks,heights_microunits=[x,y],disk_cover=cover(a+b))
if __name__=='__main__':print(certificate())

