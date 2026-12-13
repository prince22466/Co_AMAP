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

from itertools import combinations
source='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==source
raw=[]
with file.open()as f:
    for r in csv.DictReader(f):
        if r['n']=='456':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==456:break
assert len(raw)==456

# Certify a bracket for pi/2: alternating atan via Machin's identity.
def atan(q):
    z=sum((F((-1)**k,q**(2*k+1)*(2*k+1)) for k in range(24)),F(0))
    return rat(z)+I(0,rat(F(1,49*q**49)).h)
pi2=8*atan(5)-2*atan(239)
assert sm(abs(pi2-pt("1.570796326794896619231322")),".000000000000000000000015")
def fold(t):
    x=rat(t)
    return x-pi2 if big(x,1) else x
aseed=[fold(t) for x,y,t in raw]
assert all(sm(abs(t),'.7') for t in aseed)
xy=[(rat(x),rat(y)) for x,y,t in raw]
def boxcenter(j):
    high=[d[j]+H(b) for d,b in zip(xy,aseed)]
    low=[d[j]-H(b) for d,b in zip(xy,aseed)]
    return (I(max(v.l for v in high),max(v.h for v in high))+
            I(min(v.l for v in low),min(v.h for v in low)))/2
origin=(boxcenter(0),boxcenter(1))
p=[diff(u,origin)for u in xy]
r=pt('.05')
def sym(r):return I(-r.h,r.h)
def render(z): # exact endpoint numerators, denominator K
    return [z.l,z.h]
def inside(z,m,M):return big(z,m)and sm(z,M)
T=pt('21.84666719284347')
lam=pt('.999999999999990')
a=pt('.606238374894957')
U,V=vec(a),vec(a,1)
c,s=U
h=(c+s)/2
# For W<=lam*T divide all coordinates by lam, inscribing exact reference squares.
# Non-selected load-path squares have exact raw bearings, selected ones unrestricted.
arms=set()
def place(i,sgn=1):return tuple((sgn*z+sym(r))/lam for z in p[i])
def register(i,t):
    # The reference square at t, side lam, is contained in the source bearing.
    assert sm(abs(aseed[i]-t),'.00000000000001'),(i,aseed[i],t)
    assert sm(lam*2*H(aseed[i]-t),1)
def arm(ids,sgn,dim,inc):
    # Start at a wall, finish at the stop. Each edge has forced separation along dim.
    for i in ids:
        register(i,pt(0));arms.add(i)
    for i,j in zip(ids,ids[1:]):
        d=diff(place(j,sgn),place(i,sgn))
        assert big(inc*d[dim],0) and sm(abs(d[1-dim]),1),(i,j,d)
    return len(ids)
# sign, lower-x, lower-y, upper-x, upper-y, middle L->R
spec=[
(1, [*range(1,54,4),421,425,428,432,435],[436,435],
 [454],[*range(119,103,-1),452,453,454],440,445),
(-1,[118,102,86,70,417,130,133,129,132,121,122,124,125,127,128,131,126,123,120],
 [412,120],[152],[0,1,2,3,379,364,348,331,315,299,283,267,252,235,219,202,184,168,152],135,149),
(1, [*range(2,55,4),420,424,427,431],[433,432,431],
 [453,442],[*range(103,87,-1),450,442],434,441),
(-1,[117,101,85,69,416,144,146,145,147,137,138,139,140,142,143,148,141,136],
 [410,123,136],[168,169],[4,5,6,7,385,368,351,335,318,301,285,269,251,234,218,201,183,169],165,151)]
# sign inversion leaves both axes unchanged modulo pi.
pairs=[tuple(row[-2:])for row in spec]
bank={i for pair in pairs for i in pair}
def core(row):
    g,x0,y0,x1,y1,i,j=row
    assert x0[-1]==y0[-1]and x1[-1]==y1[-1]
    L,R=x0[-1],x1[-1]
    C=(arm(x0,g,0,1)-T/2,arm(y0,g,1,1)-T/2)
    D=(T/2-arm(x1,g,0,-1),T/2-arm(y1,g,1,-1))
    register(i,a);register(j,a)
    assert sm(dot(U,diff(D,C)),2)
    return g,L,R,i,j,C,D
def known_stop(g,L,i,C):
    # A fixed tilt near the upright endpoint must clear U, or x/y.
    # x/y fail against the virtual corner. Both V senses excluded directly.
    d=diff(place(i,g),place(L,g));d0=diff(place(i,g),C)
    assert big(d[0],0) and big(d[1],0)
    assert sm(d0[0],h) and sm(d0[1],h),(L,i,d0,h)
    assert sm(abs(dot(V,d)),h+pt('.5')),(L,i,d)
    assert big(dot(U,d),0)
def neg(q):return (-q[0],-q[1])
def free_outer(g,L,i,j,C):
    z=diff(place(i,g),C);zB=diff(place(j,g),C)
    d=diff(place(i,g),place(L,g));f=diff(place(j,g),place(i,g))
    v=dot(V,z);w=dot(V,zB)
    # Any active mixed-sign stop normal implies x/y separation instead.
    assert all(big(q,0) for q in d)
    assert sm(z[1],'.25')
    assert inside(v,'-.404',0) and big(w,'-.318'),(L,i,v,w)
    assert sm(abs(dot(V,f)),'.226') and inside(dot(U,f),'.86','1.14')
    assert sm(pt('1.366')*pt('1.366'),2)
    return dict(free=i,held=j,v=render(v),w=render(w),
                transverse=render(dot(V,f)),longitudinal=render(dot(U,f)))
def outer_constants():
    # Analytic proof in README. No angle search.
    assert inside(a,'.606','.607')and inside(c,'.821','.822')and inside(s,'.569','.570')
    assert big(c/2,'.404') and big(h,'.695')
    assert big(h-pt('.5'),pt('.32')*a)and sm(h-pt('.5'),pt('.324')*a)
    # At t<=a: (H(beta)-.404s)/c >= b0-k*t.
    b0=(pt('.695')-pt('.404')*pt('.570'))/pt('.822')
    k=pt('.324')/pt('.822')
    # min{.32t, .274t+.25t^2}+b0-kt > .52
    assert big(k,'.32') and big(b0-(k-pt('.32'))*a,'.52')
    assert big(b0-(k-pt('.274'))*(k-pt('.274')),'.52')
    # At t>=a: either B gap exceeds 1.195.
    assert big(pt('.274')*a+a*a/4,'.195')
    assert big((pt('.5')-pt('.404')*pt('.570'))/pt('.822')+pt('.195'),'.52')

def outer(row):
    g,L,R,i,j,C,D=core(row)
    known_stop(g,L,i,C);known_stop(-g,R,j,neg(D))
    # Two independent hypotheses. Each uses only the opposite held stop.
    return [free_outer(g,L,i,j,C),free_outer(-g,R,j,i,neg(D))]

def inner(row,chain):
    g,L,R,i,j,C,D=core(row)
    known_stop(g,L,i,C);known_stop(-g,R,j,neg(D))
    f=diff(place(j,g),place(i,g))
    # If +U fails, the only other possible fixed/fixed separator is -V.
    assert big(dot(U,f),0) and sm(dot(V,f),0)
    xarm,k,b,e,q=chain
    assert xarm[-1]==k and q in bank
    C0=(arm(xarm,g,0,1)-T/2,arm([k],g,1,1)-T/2)
    register(b,a);register(e,a)
    known_stop(g,k,b,C0)
    eb=diff(place(e,g),place(b,g))
    assert big(dot(U,eb),0)and sm(abs(dot(V,eb)),1)
    # A lower bound on e's V from its U floor and the +x wall.
    vfloor=(c*(dot(U,C0)+pt('1.5'))-(T/2-h))/s
    # q may have ANY angle. The fixed e and j faces block the inscribed disk.
    tang=[]
    for src,dst in [(e,q),(q,j)]:
        rel=diff(place(dst,g),place(src,g))
        assert big(dot(V,rel),0) and sm(abs(dot(U,rel)),'.392')
        tang.append(render(dot(U,rel)))
    switch=dot(V,place(i,g))-vfloor-2
    assert sm(switch,1)
    return dict(inner=[i,j],bypass=[k,b,e,q,j],unrestricted=q,
                tangents=tang,upper_reverse_V=render(switch),
                lower_deficit=render(1-switch))
inner_paths=[
([*range(0,53,4),422,426,429,433,436,439],439,444,451,445),
([119,103,87,71,418,402,400,403,399,413,411,409,408,405,404,401,407,410,412,406],406,386,134,149)]
outer_constants()
out=[outer(row)for row in spec[:2]]
inn=[inner(row,path) for row,path in zip(spec[2:],inner_paths)]
assert arms.isdisjoint(bank)

# Independent elimination of 434->441 transverse escape even when all other
# special labels are removed, including #445. No free-bearing edges retained here.
# Frozen nonnegative integer weights, chosen once by a floating LP (not required).
weights=[[[3, 0, -1, 'wall'], 369830935841], [[103, 1, 1, 'wall'], 258090654701], [[418, 1, 1, 'wall'], 768640406512], [[426, 1, -1, 'wall'], 231192431360], [[453, 0, 1, 'wall'], 372245571587], [[3, 7, 0], 369830935841], [[7, 11, 0], 369830935841], [[11, 15, 1], 369831088254], [[15, 19, 0], 369831088254], [[19, 23, 0], 369831187080], [[23, 27, 0], 369831235234], [[27, 31, 0], 369831271605], [[31, 35, 0], 369831303091], [[35, 39, 0], 369831323283], [[39, 43, 0], 369831336595], [[43, 47, 0], 369831348181], [[47, 51, 1], 369831352048], [[51, 55, 0], 369831352048], [[55, 419, 0], 236115268586], [[55, 419, 1], 133716083463], [[88, 89, 2], 258090654701], [[88, 450, 2], 258090654701], [[89, 90, 2], 258090654701], [[90, 91, 2], 258090654701], [[91, 92, 2], 258090654701], [[92, 93, 2], 258090654701], [[93, 94, 2], 258090654701], [[94, 95, 2], 258090654701], [[95, 96, 2], 258090654701], [[96, 97, 2], 258090654701], [[97, 98, 2], 258090654701], [[98, 99, 2], 258090654701], [[99, 100, 2], 258090654701], [[100, 101, 2], 258090654701], [[101, 102, 2], 258090654701], [[102, 103, 2], 258090654701], [[387, 388, 3], 768640424899], [[387, 398, 2], 768640489822], [[388, 389, 3], 768640406552], [[389, 390, 2], 768640406552], [[390, 391, 2], 768640421156], [[391, 392, 2], 768640443272], [[392, 393, 2], 768640456238], [[393, 394, 3], 768640458808], [[394, 395, 2], 768640458808], [[395, 396, 2], 768640469130], [[396, 447, 2], 768640470818], [[398, 414, 2], 768640829355], [[414, 415, 3], 768640858271], [[415, 416, 3], 768640406512], [[416, 417, 2], 768640406512], [[417, 418, 2], 768640406512], [[419, 423, 0], 369831353992], [[423, 424, 3], 231192431360], [[423, 446, 1], 436442803633], [[424, 425, 2], 231192431360], [[425, 426, 2], 231192431360], [[434, 441, 2], 653314326786], [[434, 443, 2], 653314326786], [[441, 442, 0], 452965287422], [[442, 450, 2], 258090654701], [[442, 453, 0], 372245571587], [[443, 447, 3], 651763225968], [[446, 447, 0], 436442803633]]
def weighted():
    S=pt("21.846667192844")
    coeff={};rhs=pt(0);sw=0;rows=[];nl=[]
    def acc(i,k,d):
        coeff[i,k]=coeff.get((i,k),pt(0))+d
    for row,w in weights:
        assert isinstance(w,int)and w>0
        if len(row)==4:
            i,k,b,_=row
            v=S/2-H(aseed[i])-b*p[i][k]
            acc(i,k,pt(b*w));sw+=w
            rhs+=v*w
            rows.append([row,w,render(v)])
            continue
        i,j,m=row
        dx=diff(p[j],p[i]);g=pt('.5')+H(aseed[i]-aseed[j])
        base=[vec(aseed[t],k)for k in (0,1)for t in (i,j)]
        n=base[m]
        if sm(dot(n,dx),0):n=neg(n)
        assert big(dot(n,dx),0)
        allowed=[]
        for z in base:
            for a0 in (z,neg(z)):
                gap=dot(a0,dx)-g
                if sm(gap+2*r*(abs(a0[0])+abs(a0[1])),0):continue
                if (i,j)==(434,441):
                    # Only this pair is branched, and only its -V branch is being bounded.
                    assert m==2
                    if sm(abs(dot(U,a0))-pt('.9'),0):
                        assert sm(dot(V,a0),'-.99')
                    else:
                        assert big(dot(U,a0),'.99')
                        continue
                beta=gap+2*r*(abs(a0[0]-n[0])+abs(a0[1]-n[1]))
                allowed.append(beta)
        assert allowed
        if (i,j)==(434,441):
            # Include even the enlarged branch in the common inscribed-square frame.
            allowed.append(dot(neg(V),dx)-lam+2*r*(abs(V[0]+n[0])+abs(V[1]+n[1])))
        nl.append(len(allowed))
        bound=functools.reduce(hi,allowed)
        for k in (0,1):
            acc(i,k,n[k]*w);acc(j,k,-n[k]*w)
        rhs+=bound*w
        rows.append([row,w,render(bound),len(allowed)])
    active={i for i,k in coeff}
    assert bank & active=={434,441}
    residual=sum((abs(v)for v in coeff.values()),pt(0))*r
    rhs=(rhs+residual)*2/sw
    assert sm(rhs,'-.00136'),rhs
    return dict(S=render(S),active=sorted(active),width_gain_upper=render(rhs),
                switched_W_lower=render(S-rhs),weighted_rows=len(rows),
                signed_candidates_retained=sum(nl),multiplicity_max=max(nl),
                sum_wall_weights=sw,coefficient_residual_cost=render(residual),
                details=rows)
dual=weighted()

def coverage():
    a,b,c,d=map(set,pairs)
    table=[]; unblocked=[]
    for n in range(9):
        subsets=[]
        for tup in combinations(sorted(bank),n):
            chosen=set(tup)
            intact=[]
            if not chosen & a:intact.append('outer440')
            if not chosen & b:intact.append('outer135')
            if not chosen & c:intact.append('inner434+weighted')
            if not chosen & d and 149 not in chosen:intact.append('inner151+149')
            charged=[]
            if len(chosen&a)<2:charged.append('outer440')
            if len(chosen&b)<2:charged.append('outer135')
            if not chosen&c:charged.append('inner434')
            if not chosen&d:charged.append('inner151')
            if not charged:subsets.append(tup)
            if n==4:
                table.append(dict(roles=tup,one_per_pair=all(chosen&x for x in (a,b,c,d)),
                                  omitted_selected=tuple(intact),physical=tuple(charged)))
        unblocked.append(subsets)
    assert len(table)==70 and sum(r['one_per_pair']for r in table)==16
    assert sum(bool(r['omitted_selected'])for r in table)==46
    assert all(r['physical'] for r in table)
    assert all(len(r['physical'])==2 for r in table if r['one_per_pair'])
    assert [len(x)for x in unblocked]==[0,0,0,0,0,0,4,4,1]
    return dict(quartets=table,unblocked_by_size=unblocked)
report=coverage()
report.update(dict(n=456,pin=source,denominator=K,origin=list(map(render,origin)),
                   lambda_interval=render(lam),T_interval=render(T),
                   forced_width_strictly_over=render(lam*T),
                   unscaled_critical=render((2+20*c+21*s)/(c+s)),
                   arms=sorted(arms),outer_guards=out,inner_guards=inn,independent_weighted=dual))
blob=json.dumps(report,indent=2,sort_keys=True)+'\n'
if __name__=='__main__':
    if len(sys.argv)>1:
        target=Path(sys.argv[1])
        target.mkdir(exist_ok=True,parents=True)
        (target/'proof.json').write_text(blob)
    print('n=456, W > %d.%024d'%divmod((lam*T).l,K))
    print('Inner reverse V caps:', ['%d.%024d'%divmod(row['upper_reverse_V'][1],K) for row in inn])
    print('Independent switched 434-441 lower bound: %d.%024d'%divmod(dual['switched_W_lower'][0],K))
    print('Unchanged deletion-only closures 46/70; paid free-bearing closures 70/70.')
    print('Unexcluded minimum register sets (not feasibility):',report['unblocked_by_size'][6])
    print('Proof sha256:',hashlib.sha256(blob.encode()).hexdigest())

