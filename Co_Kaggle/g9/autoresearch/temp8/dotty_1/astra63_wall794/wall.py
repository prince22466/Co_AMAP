from pathlib import Path
from fractions import Fraction as F
import csv,sys,hashlib,json,math,functools
K=10**14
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
    return I(trig(m.h)[0].l,trig(m.l)[0].h),I(trig(a.l)[1].l,trig(a.h)[1].h)
def H(a):c,s=cs(a);return (c+abs(s))/2
def Q(a):c,s=cs(a);return (c-abs(s))/2
def vec(a,vertical=0):
    c,s=cs(a);return (-s,c)if vertical else (c,s)
def dot(e,p):return e[0]*p[0]+e[1]*p[1]
def diff(x,y):return x[0]-y[0],x[1]-y[1]
def rat(t):
    f=F(t)*K;return I(f.numerator//f.denominator,-(-f.numerator//f.denominator))
import itertools
source='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==source
raw=[]
with file.open()as f:
    for r in csv.DictReader(f):
        if r['n']=='794':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==794:break
assert len(raw)==794
M=pt('28.676107142')
W=pt('28.680710')
A=pt('.38491958427134');B=pt('.40408842847393')
C,S=cs(A);c,s=cs(B)
left=[292,293,294,295,296,297,298,307,415,405,395,385,375,365,355,345]
high=[324,320,321,311,328,329,326,327,331]+left[8:]
top132=[330]+list(range(758,776));top207=[324]+list(range(560,578))
core=[332,309,130,131,132]
post=list(range(199,208))
head={199:[199,191,183,175,166],200:[200,191,183,175,166],
      201:[201,192,183,175,166],202:[202,193,184,175,166],
      203:[203,194,185,176,167]}
paths={i:[seq+[157,148,140,133,332]if i!=203 else seq+[158,149,141,134,332],
          seq+[158,150,143,137,132]] for i,seq in head.items()}
front=set(post+core+sum((x+y for x,y in paths.values()),[]))
allroles=front|set(left+high+top132+top207+[278,312])
assert len(allroles)==100 and not allroles&{154,250}
angle={i:A for i in front}
for i in [183,184,185]:angle[i]=pt('.38218728780849')
for i in [203,204,205,206,207]:angle[i]=B
angle.update({193:pt('.38687619964708'),194:pt('.39705437867629'),
              199:pt('.36356529561730'),202:pt('.38893035139412')})
for i in allroles-front-{312}:angle[i]=pt(0)
assert len(angle)==99
ref={i:(rat(x),rat(y))for i,(x,y,_)in enumerate(raw)}
def edges(q):return zip(q,q[1:])
def gate_check():
    # The certificate has no global center box. Check that the *special case*
    # of independent moves by .050 Euclidean is inside every relative guard.
    r=pt('.100001')
    for i,ang in angle.items():
        assert sm(abs(rat(raw[i][2])-ang),'.00000000000003'),(i,raw[i],ang)
    assert sm(abs(rat(raw[312][2])-pt('1.5707963267949')),'.001')
    def pair(i,j):return diff(ref[j],ref[i])
    def within(z,l,h):
        assert big(z-r,l) and sm(z+r,h),(z,l,h)
    uset={p for family in paths.values()for q in family for p in edges(q)}
    special={(199,191),(191,183),(183,175)}
    for i,j in uset:
        d=pair(i,j)
        assert big(dot((C,S),d),r)
        within(dot((-S,C),d),0 if (i,j)in special else '-.949','.949')
    for i,j in list(edges(core))+list(edges(post)):
        d=pair(i,j)
        assert big(dot((-S,C),d),r)
        within(dot((C,S),d),'-.949','.949')
    for rlist,axis,sign in [(left,0,-1),(high,0,-1),(top207,1,1),(top132,1,1)]:
        for i,j in edges(rlist):
            z=pair(i,j)
            assert big(sign*z[axis],r)
            within(z[1-axis],'-.999','.999')
    for i,j,k,l,h in [(278,199,0,0,'.779'),(132,330,0,0,'.949'),
                      (207,324,0,'-.749','.749'),(292,207,1,'-.699',0),
                      (330,312,1,'-.199','.199')]:
        z=pair(i,j);within(z[k],l,h);assert big(z[1-k],r)
    assert big(pair(293,311)[1],r) and big(pair(311,293)[0],r)
    # #312 may have any folded angle up to .2; the full horizontal
    # chord through #330 is therefore on the right, with length >= 1.
    assert big(Q('.2'),'.20')
    # No reversed or transverse SAT face can meet the U/V path guard.
    assert all(sm(abs(t-A),'.022')for i,t in angle.items()if i in front)
    assert sm(pt('.95')+pt('1.04')*pt('.022'),1)
    assert big(cs('.022')[0]*pt('1.04')-pt('.95')*pt('.022'),pt('.5')+H('.022'))
    assert all(sm(abs(angle[i]-angle[j]),'.022') for i,j in list(uset)+list(edges(post)))
    # Corner cases of the four frame transitions; see README.
    ca,sa=cs(angle[199]);z=pt('.5')+H(angle[199])
    assert sm(ca*pt('.780')+sa*z,z)
    z=pt('.5')+H(B)
    assert sm(c*pt('.75')+s*z,z)
    assert sm(s*z+c*pt('.7'),z)
    assert sm(pt('.20')*abs(cs('.20')[1])/cs('.20')[0],pt('.05'))
    # #312 right-hand chord ordering follows e.g. from inscribed disks.
    # For |dy|<=.2, |dx|>=sqrt(.96)>.97.
    assert sm(pt('.97')*pt('.97')+pt('.20')*pt('.20'),1)
    return dict(u_steps=len(uset),v_steps=12,west_high_stagger=(1-pair(293,311)[1]).l)
def fee(i,j):
    k=pt('.5')+H(angle[i]-angle[j])
    if (i,j)in [(199,191),(191,183),(183,175)]:
        assert max(angle[i].h,angle[j].h)<=A.h
        return k
    return k-pt('.95')*hi(abs(angle[i]-A),abs(angle[j]-A))
def load(w):
    # The better (smaller U) of #132 and #332 bounds every central
    # shoulder. This works even if neither of their centers is pinned.
    cap=C*(w-H(A))+S*(w-19-H(A))-4*S*C
    cap_other=C*(w-pt('1.5'))+S*(w-pt('18.5'))-pt('.5')-H(A)
    assert big(cap,cap_other)
    end=c*(w-19-H(B))-s*(16+H(B))
    end_other=c*(w-pt('18.5'))-s*pt('16.5')-pt('.5')-H(B)
    assert big(end,end_other)
    fees={}
    for i,(l,r)in paths.items():
        assert l[0]==r[0]==i and l[-1]==332 and r[-1]==132
        assert len(l)==len(r)==10
        fees[i]=I(min(sum(fee(x,y)for x,y in edges(path)).l for path in [l,r]))
    gaps={}
    for a0,a1,a2 in itertools.product([0,1],repeat=3):
        owners=[199+a0,200,201+a1,202+a2,203,204,205,206]
        beta=[angle[i]-A for i in owners]
        assert all(beta[k].l<=beta[k+1].l for k in range(7))
        slope=[-S/C]+[cs(t)[1]/cs(t)[0]for t in beta]
        total=(1+H(angle[199]))/C
        for k,(i,j)in enumerate(edges(post)):
            assert owners[k]in [i,j]
            total+=(pt('.5')+H(angle[i]-angle[j]))/cs(beta[k])[0]
            if beta[k].l==(beta[k-1].l if k else -A.l):continue
            assert big(slope[k+1],slope[k]) and i in fees
            total-=(slope[k+1]-slope[k])*(cap-fees[i])
        gaps[f'{a0}{a1}{a2}']=(cs(B-A)[0]*total-end).l
    assert min(gaps.values())>0
    return dict(width=w.l,projection_floor=I(min(gaps.values())).l,
        extra_if_132_switches=(cap-cap_other).l,extra_if_207_switches=(end-end_other).l,
        required_left_slip=(I(min(gaps.values()))/s).l,
        row_costs={str(i):z.l for i,z in fees.items()},gaps=gaps)
def prove():
    out=dict(source=source,K=K,labels=sorted(allroles),guards=gate_check(),
             gate=load(M),robust=load(W))
    assert sm(pt('28.67610714118064')*pt('1.00015'),W)
    assert sm(pt('28.67610714118064')*pt('1.0000000000001'),M)
    assert sm(pt('.999')*pt('1.00015'),1)and sm(pt('.949')*pt('1.00015'),'.95')
    assert out['gate']['required_left_slip']>0
    return out
if __name__=='__main__':
    proof=prove()
    path=Path(sys.argv[1])/'proof.json';s1=json.dumps(proof,indent=2,sort_keys=True)+'\n'
    if '--write'in sys.argv:
        path.parent.mkdir(exist_ok=True,parents=True);path.write_text(s1)
    else:assert path.read_text()==s1
    print({k:v for k,v in proof.items()if k!='labels'})

