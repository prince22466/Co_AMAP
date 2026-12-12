from pathlib import Path
from fractions import Fraction as F
import csv,sys,hashlib,json,math,functools
K=10**18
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
    # cos through degree 18 and sin through 19 on [-1,1].
    # Each first omitted term < 1 / 20! < 1/K.
    assert -K<=x<=K
    if x==0:return pt(1),pt(0)
    a=I(x); z=a*a; C=S=pt(1)
    for k in range(9,0,-1):
        C=1-z*C/((2*k)*(2*k-1)); S=1-z*S/((2*k)*(2*k+1))
    err=I(-1,1)
    return C+err,a*S+err
def cs(a):
    a=pt(a);m=abs(a)
    if m.h>K:
        assert m.h<scalar('1.7')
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

source='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==source
raw=[]
with file.open()as f:
    for r in csv.DictReader(f):
        if r['n']=='365':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==365:break
assert len(raw)==365
# Use literal CSV coordinates, not numerically rescaled reference points.
P=[(rat(x),rat(y))for x,y,t in raw]
R=pt('.055')
Rt=span('1.414213562373095048','1.414213562373095049')
assert Rt.l**2<2*K*K<Rt.h**2
PI4=span('.7853981633974482','.7853981633974484')
assert big(*cs(I(PI4.l))) and sm(*cs(I(PI4.h)))
def uv(i):
    x,y=P[i]
    return (x+y)/Rt,(y-x)/Rt


# The reference body: two end triples, two longitudinal rays, nine
# extended upright strings. Neighbors are not assumed to be touching.
triple=[[129,3,4,5,114],[196,67,65,66,181]]
rays=[[115,1,4,8,12,15,18,21,24,28],[182,68,65,61,58,55,52,49,48,44]]
arms={
    115:{'B':[112]},182:{'R':[179,345],'T':[363]},
    129:{'T':[130,131,133,135,137,154,148,145,142,81,80,99,287,284,347]},
    114:{'R':[117,120,124,127,146,143,141,175,88,87,103,297,296,295,329],'B':[111]},
    196:{'L':[197,198,200,202,204,253,244,234,227,219,213,286,285,284],'T':[361]},
    181:{'R':[178,342],'B':[184,187,191,194,239,232,226,321,314,308,303,299,296,294]}
}
upright=set(arms)|{j for dic in arms.values()for path in dic.values()for j in path}
tilts=set(sum(triple+rays,[]))-upright
sentinels=upright|tilts
inside=[32,35,38,41]
assert len(tilts)==22 and sentinels.isdisjoint(inside)

def wall_check():
    links=0;worst=0;stack={}
    for i,di in arms.items():
        wt={k:pt('.5')for k in 'LBRT'}
        for d,sw in di.items():
            wt[d]+=len(sw)
            a=int(d in 'BT');sign=1 if d in 'RT' else -1
            for j,k in zip([i]+sw,sw):
                z=diff(P[k],P[j]);links+=1
                assert big(sign*z[a],2*R)
                rho=abs(z[1-a])+2*R
                assert sm(rho,1)
                worst=max(worst,rho.h)
        stack[i]=wt
    # Lower-left normalized coordinates in the two charts are (x,y),
    # and (W-1-y,W-1-x); derive all bounds from arm lengths.
    for i,(l,t,r)in enumerate([(115,129,114),(182,196,181)]):
        X,Y,H,J=('L','B','R','T')if not i else ('T','R','B','L')
        A=stack[l];B=stack[t];C=stack[r]
        h=-i
        # reflected lower bounds are arm lengths minus 1, upper bounds
        # are W minus (opposite arm length plus 1).
        assert A[X].l+h*K==scalar('.5')
        assert A[Y].l+h*K==scalar('1.5')
        assert B[X].l+h*K==scalar('.5')
        assert B[J].l-h*K==scalar('15.5')
        assert C[H].l-h*K==scalar('15.5')
        assert C[Y].l+h*K==scalar('1.5')
    return dict(uprights=len(upright),tilts=len(tilts),roles=len(sentinels),
                arm_links=links,max_cross_K=worst)

def frame(d,f):
    return (-d[1],-d[0])if f else d
def face_guard():
    # Forbid every signed alternate for all legal movements. Work
    # directly in the reflected endpoint frame for the second half.
    marg=2*K;tests=0;angles=list(step('.68','.78','.001'))
    for a in angles:
        c,s=cs(a);U=(s,c);T=(c,-s)
        for f in [0,1]:
            for path,target,cross in [(triple[f],T,U),(rays[f],U,T)]:
                for i,j in zip(path,path[1:]):
                    d=frame(diff(P[j],P[i]),f)
                    mix=(i in upright or j in upright)
                    gate=pt('.5')+H(a)if mix else pt(1)
                    assert big(dot(target,d),2*R)
                    alt=[abs(dot(cross,d))]
                    if mix:alt.extend(map(abs,d))
                    for z in alt:
                        left=(gate-z-2*R).l
                        assert left>0,(i,j,a,left)
                        marg=min(marg,left);tests+=1
    # All four registered center roles remain inside the freely
    # reorderable bridge corridor, including simultaneous motion.
    u0,v0=uv(28);u1,v1=uv(44);leave=2*K
    for i in [28,*inside,44]:
        u,v=uv(i)
        slack=min((v-R-pt('.61')).l,(pt('.87')-v-R).l)
        assert slack>0,(i,v)
        leave=min(leave,slack)
        if i in inside:
            assert big(u-u0,2*R) and big(u1-u,2*R)
    return dict(angle_bins_per_bank=len(angles),alternate_unsigned_tests=tests,
        min_margin_K=marg,min_registered_strip_margin_K=leave)

def telescope():
    # In diagonal coordinates v in [.61,.87], d=v-.47 is in [.14,.40].
    # f(a)=clip(tan a,-.15,.15). For any two ordered nonintersecting
    # unit squares, du>=1+f(a)d0-f(b)d1. See README for the derivation.
    m=pt('.40');h=pt('.26');k=pt('.15')
    target=2*m*k
    assert sm((1+target+h)/Rt,1) # an almost-vertical SAT face is harmless
    assert big(1-h*h,(1-h*k)*(1-h*k)) # scalar penalty for clipping
    def T(d):
        c,s=cs(d);return (c+s-1)/2
    # concavity of the orientation-change cost
    assert big(T('.30'),pt('.30')*m*(1+k*k))
    assert big(T('.30'),target)and big(T('1.27'),target)
    c,s=cs(pt('1.27')-PI4)
    assert big(s,h)and big(s/c,k)
    tail=list(step('1.27','1.571','.05'));worst=K
    for d in tail:
        c,s=cs(I(d.l)-PI4)
        gain=1/c-1-h*(s/c-k)+T(I(d.h))-target
        assert big(gain,0)
        worst=min(worst,gain.l)
    assert sm(2*PI4,'1.571')
    return dict(tail_cells=len(tail),min_tail_margin_K=worst)

def cap(w,m):
    # Both banks are separate variables in [.68,.78]. The transverse
    # constraint is strictly decreasing throughout; test once at m.
    w=pt(w);m=pt(m)
    c,s=cs(m)
    derivative=(w-18)*c-(w-17)*s
    reject=(w-17)*c+(w-18)*s-3
    assert sm(reject,0)and sm(derivative,0)
    # End corrections are uncapped: tan(pi/4-a) < .15.
    b,t=cs(PI4-pt('.68'))
    assert sm(t/b,'.15')and big(PI4,'.78')
    # For gamma=pi/4-a the obligated diagonal projection plus the
    # telescoping correction grows strictly with gamma; both banks pay.
    b,t=cs(PI4-m)
    v=pt('8.5')/b+3/Rt+(1/Rt-pt('.47'))*t/b
    allowance=Rt*(w-1)-2*v
    assert sm(allowance,5)
    return dict(W_K=w.h,angle_upper_K=m.h,triple_residual_K=reject.h,
        left_end_min_K=v.l,adjusted_advance_upper_K=allowance.h,interior_cap=3)
def proof():
    # At the material gate we may first independently perturb the
    # prescribed orientations, then inscribe and magnify back to unit.
    e=pt('.00005');gate=pt('19.594535464849556')
    assert sm(gate*(1+e),'19.5956')
    assert sm(pt('.052')+e*Rt*gate,R)
    # Source belongs to this bearing neighborhood up to machine-size
    # differences mod pi/2. Unconstrained roles are not read here.
    for i in sentinels:
        a=rat(raw[i][2])
        t=pt(0) if i in upright else pt('.736864921170731')*(1 if i>30 else -1)
        assert any(sm(abs(a-t-j*2*PI4),'0.00000000001') for j in [0,1]),(i,a)
    return dict(source=source,K=K,arms=wall_check(),sat=face_guard(),
                angle_lemma=telescope(),gate=cap('19.594535465','.724'),
                broader=cap('19.5956','.727'))
if __name__=='__main__':
    out=proof();print(out)
    path=Path(sys.argv[1])/'proof.json';text=json.dumps(out,indent=2,sort_keys=True)+'\n'
    if '--write'in sys.argv:
        path.parent.mkdir(exist_ok=True,parents=True);path.write_text(text)
    else:assert path.read_text()==text

