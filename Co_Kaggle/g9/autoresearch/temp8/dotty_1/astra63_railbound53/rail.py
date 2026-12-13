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
import hashlib,json
M=10**6
LW=3911500

def marker():
    k=isqrt(2*K*K); R=I(k,k+1)
    g=pt('.999'); lo,hi=pt('.8250'),pt('.9989')
    w=pt('7.817876')
    assert sm(hi,g)and big(lo+7*g,w)
    assert sm(g*pt('1.001'),1)
    assert sm(pt('.497')*pt('1.0015')+R*pt('.0015'),'.5')
    c,s=cs('.070')
    y0=(g*R/4+pt('1.997')*s)/c
    y1=(g*R/4+pt('1.003')*s)/c
    assert sm(y0,'.497')and sm(y1+pt('.025'),'.497')
    assert sm(pt('.006')*pt('.05'),pt('.025')*pt('.025')*pi2/2)
    assert big(pt('3.994'),g*R*2)
    margin=pt('3.994')+R*(hi-lo)-3*g*R
    assert big(margin,0)
    return dict(W='7.817876',rail_center_rad='.0015',rail_shift_rad='.070',
                pitch='.999',p_range=['.825','.9989'],outer_rad='.001',
                max_transverse=y0.h,seam_transverse=y1.h,third_margin=margin.l,
                scale=K,hits=5,near_axis_upper=44)

@functools.lru_cache(None)
def vertex(k):
    c,s=cs(pi2/2+rat(F(k,2*M)))
    def conv(x):
        a=(x.l*M+K//2)//K
        assert max(abs(p*M-a*K)for p in (x.l,x.h))<K
        return a
    return conv(c),conv(s)

def lines(R,c,s,z):
    pitch=z-50
    off=4*pitch-LW-1
    assert off>0
    # Nominal x or y probes, in integer microunits. R uses local
    # coordinates (cx+sy,sx-cy) with coefficients scaled by M.
    for axis,(A,B,C,D) in enumerate([(c,s,s,-c),(s,c,-c,s)]):
        assert B>0 and D
        for t in (0,-off,off):
            count=[];bars=[]
            for i in range(-3,4):
                x=t+i*pitch;G=[]
                for u,v,m,n in R:
                    if u>=v or m>=n:continue
                    p,q=u*M-A*x,v*M-A*x
                    if D>0:r,w=m*M-C*x,n*M-C*x
                    else:r,w=C*x-n*M,C*x-m*M
                    lo=max(-LW,-((-p)//B),-((-r)//abs(D)))
                    hi=min(LW,q//B,w//abs(D))
                    if lo<hi:G.append((lo,hi))
                e=-LW;f=0
                for m,y in sorted(G)+[(LW,LW)]:
                    k=max(0,m-e)//z
                    for j in range(k):
                        lower=m-(k-j)*z;upper=e+(j+1)*z
                        assert lower<upper
                        bars.append((axis,x,lower,upper))
                    f+=k
                    e=max(y,e)
                count.append(f)
            assert sum(count)==len(bars)
            yield (axis,t,count),bars

def cover(R,c,s,bars):
    # The approximate transform is an isometry times sqrt(c²+s²)/M.
    assert c*c+s*s >= 999900**2
    assert all(u<v and p<q for u,v,p,q in R)
    stats=Counter()
    def proof(l,r,b,t,depth,B):
        stats['nodes']+=1
        stats['max_depth']=max(depth,stats['max_depth'])
        J=[]
        for axis,x,y,z in B:
            i,j,k,m=(l,r,b,t)if axis==0 else(b,t,l,r)
            if max(0,y-k,m-z)**2+max(abs(i-x),abs(j-x))**2<(M//2)**2:
                stats['line']+=1
                return True
            if max(0,y-m,k-z)**2+max(0,i-x,x-j)**2<(M//2)**2:J.append((axis,x,y,z))
        for u,v,p,q in R:
            dx=max(0,u*M-(c*l+s*b),c*r+s*t-v*M)
            dy=max(0,p*M-(s*l-c*t),s*r-c*b-q*M)
            if dx*dx+dy*dy<(499900*M)**2:
                stats['held']+=1
                return True
        if depth>=13:return False
        x=(l+r)//2;y=(b+t)//2
        for i,j in ((l,x),(x,r)):
            for u,v in ((b,y),(y,t)):
                if not proof(i,j,u,v,depth+1,J):return False
        return True
    b=LW-M//2
    if proof(-b,b,-b,b,0,bars):
        assert stats['nodes']*3+1==4*(stats['line']+stats['held'])
        return dict(stats)

def chart(d,z,angle,joint):
    assert 2*H(pt(angle)).h*z<K*M
    assert sm(pi2/5,'.315')
    D=rat(F(d,M))
    assert sm((pt('.5')-2*D)*(1+D)+pt('1.415')*D,'.5')
    hist=Counter();scores=Counter();leaves=[]
    disks=Counter();maxdepth=0
    def add(a,b,l,r,lev,k,way):
        nonlocal maxdepth
        hist[lev]+=1;scores[k]+=1
        leaves.append([a,b,l,r,k,way])
        if 'cover'in way:
            S=way['cover'];maxdepth=max(maxdepth,S['max_depth'])
            for h in ('nodes','line','held'):disks[h]+=S.get(h,0)
    def f(a,b,l,r,lev):
        assert lev<=20
        c,s=vertex(a+b)
        dr=2*d+12+3*(b-a)
        h=500000-dr
        # Independently wall-test the two exposed tips using an explicit
        # bound on movement of a point in the protected tilt frame.
        h0=500000-2*d
        U,V=l+3*M+h0,M+h0
        assert 0<U<=5500000 and 0<V<=1500000 and U*U+V*V<6000000**2
        tip=max(c*U+s*V,s*U-c*(M-h0))
        guard=LW+10+3*(b-a)
        if tip>guard*M:
            return add(a,b,l,r,lev,0,dict(wall_margin=tip-guard*M))
        R=[(-h,h,-h,h)]
        for j in range(4):
            u,v=r+j*M-h,l+j*M+h
            R.extend([(u,v,M-h,M+h),(-v,-u,-M-h,-M+h)])
        assert c*c+s*s>=999900**2
        # All inverse images of nonempty guaranteed rectangles are
        # within radius 6, even if they protrude outside the test box.
        assert 5500000**2+1500000**2 < (6*999900)**2
        assert all(max(abs(u),abs(v))<=5500000 and max(abs(m),abs(n))<=1500000 for u,v,m,n in R)
        P=[];B=[]
        if h>0 and r-l<2*h:
            for probe,bars in lines(R,c,s,z):
                k=len(bars)
                if k<42 or (k==42 and not joint):
                    return add(a,b,l,r,lev,k,dict(probe=probe))
                if k==42:
                    P.append(probe);B+=bars
            if P:
                C=cover(R,c,s,B)
                if C:return add(a,b,l,r,lev,42,dict(families=P,cover=C))
        if (b-a)*6>r-l:
            m=(a+b)//2
            f(a,m,l,r,lev+1);f(m,b,l,r,lev+1)
        else:
            m=(l+r)//2
            f(a,b,l,m,lev+1);f(a,b,m,r,lev+1)
    f(0,315000,-1500000,2000000,0)
    assert max(scores)<=42
    if joint:assert disks['nodes']>0
    digest=hashlib.sha256(json.dumps(leaves,sort_keys=True).encode()).hexdigest()
    return dict(scale=M,W='7.823',theta_micro=[0,315000],lambda_micro=[-1500000,2000000],
                d=d,z=z,outside_angle=angle,leaves=len(leaves),digest=digest,
                wall_or_upper_hist=dict(scores),depth_hist=dict(hist),
                disk_totals=dict(disks),disk_depth=maxdepth,
                examples=[next(k for k in leaves if k[4]==j)for j in sorted(scores)],
                min_off_axis=3 if joint else 2)

def certificate():
    return dict(rail=marker(),broad=chart(25000,978000,'.022',False),
                coupled=chart(5000,990000,'.010',True))
if __name__=='__main__':print(json.dumps(certificate(),indent=2))

