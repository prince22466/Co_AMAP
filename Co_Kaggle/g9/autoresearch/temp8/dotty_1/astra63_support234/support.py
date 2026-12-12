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
        if r['n']=='234':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==234:break
assert len(raw)==234
offset=pt('7.9022808220337')
P=[(rat(x)+offset,rat(y)+offset)for x,y,t in raw]
A=pt('-.4637008909122724')
def bearing(i):
    if i<68 or i==203:return A
    if i<=98 or i==204:return rat(raw[i][2])
    return pt(0)
X=(pt(1),pt(0));Y=(pt(0),pt(1))
U=vec(A);V=vec(A,1)
def perp(e):return -e[1],e[0]
def neg(e):return -e[0],-e[1]
def margin(i,j):return pt('.5')+H(bearing(i)-bearing(j))
def size(i):return H(bearing(i))
def shifted(t,x):return I(t.l-x.h,t.h+x.h)
def aliases(a,b):
    # Match components exactly for repeated local axes.
    return all((x.l,x.h)==(y.l,y.h) for x,y in zip(a,b))
def normals(i,j,r,box=None):
    g=margin(i,j);d=diff(P[j],P[i]);out=[]
    for a in [bearing(i),bearing(j)]:
        for b in [0,1]:
            n=vec(a,b)
            for e in [n,neg(n)]:
                if sm(dot(e,d)+2*r,g): continue
                if box is not None and sm(dot(e,box),g):continue
                if not any(aliases(e,f)for f in out):out.append(e)
    assert out,(i,j)
    return out
def force(i,j,e,r,box=None):
    v=normals(i,j,r,box)
    assert len(v)==1 and aliases(v[0],e),(i,j,e,v)
def path(ids,e,r):
    for i,j in zip(ids,ids[1:]):
        assert bearing(i).l==bearing(j).l
        force(i,j,e,r)
    return len(ids)-1
def run(ids,e,r):
    # Any active separating normal can earn this lower bound on
    # the projection of the link. Permit each link to choose freely.
    F=perp(e)
    val=pt(0)
    for i,j in zip(ids,ids[1:]):
        q=shifted(dot(F,diff(P[j],P[i])),2*r)
        opts=[]
        for n in normals(i,j,r):
            k=dot(n,e);assert big(k,0),(i,j,n,e)
            opts.append(((margin(i,j)-dot(n,F)*q)/k).l)
        val+=I(min(opts))
    return val
def wallbox(i,j,r,lower_i=None,upper_j=None):
    # Clip only a true lower y on i or upper y on j.
    d=diff(P[j],P[i])
    y0=shifted(P[i][1],r);y1=shifted(P[j][1],r)
    if lower_i is not None:y0=I(max(y0.l,lower_i.l),y0.h)
    if upper_j is not None:y1=I(y1.l,min(y1.h,upper_j.h))
    return shifted(d[0],2*r),y1-y0

# Endpoints, vertical wall strings, and lower support where present.
BLADES=[
 (8, [183,184,185,186,187,188,189,190,191,225], []),
 (14,[165,166,167,168,169,170,171,172,173,224], []),
 (30,[148,149,150,151,152,153,154,155,222], [138]),
 (36,[130,131,132,133,134,135,136,137,220], [120])]
FORWARD={6:[203],7:[203],11:[6],12:[6,7],13:[7],17:[11],18:[11,12],
 19:[12,13],22:[17],23:[17,18],24:[18,19],28:[22,23],29:[23,24],
 34:[28,29],35:[29],41:[34,35]}
def onward(i):
    if i==203:yield [i];return
    for j in FORWARD[i]:
        for rest in onward(j):yield [i]+rest
def blade(i,top,bot,r,w):
    j=i+5;c,s=U[0],V[0];h=H(A)
    path(top,Y,r)
    yseat=w-len(top)+pt('.5')
    force(j,top[0],Y,r,wallbox(j,top[0],r,upper_j=yseat))
    if bot:force(bot[0],i,Y,r,wallbox(bot[0],i,r,lower_i=pt('.5')))
    assert len(top)+len(bot)==10
    # A common line parallel to V cuts every interior in a full chord
    # of at least one, independent of bearing. Endpoint chords are
    # centered on their projections and have length one.
    bound=max(abs(dot(U,diff(P[k],P[i]))).h for k in range(i,j+1))+r.h
    assert bound<scalar('.2071')and 2*scalar('.7071')**2<K**2
    for k in range(i,j):assert big(dot(V,diff(P[k+1],P[k])),2*r)
    dy_upper=w-10-2*h
    x_gain=(5-c*dy_upper)/s-(P[j][0]-P[i][0])
    y_drop=P[j][1]-(w-len(top)-h)
    u_gain=(5*c-dy_upper)/s
    return set(top+bot+list(range(i,j+1))),x_gain,y_drop,u_gain
def tier1(w,r):
    sets=[];receipts=[]
    for i,t,b in BLADES:
        labels,xg,yd,ug=blade(i,t,b,r,w)
        assert big(yd,0)and big(xg,r)and big((xg-r)*(xg-r)+yd*yd,r*r)
        sets.append(labels)
        receipts.append(dict(first=i,x_shear_K=xg.l,top_drop_K=yd.l,
                        excess_squared_K2=((xg-r)*(xg-r)+yd*yd-r*r).l*K))
    assert all(not a&b for a,b in combinations(sets,2))
    return dict(W_K=w.h,r_K=r.h,roles=len(set.union(*sets)),blades=receipts)
def lower(w,r):
    cases=[];receipts=[]
    c,s=U[0],V[0]
    force(203,226,U,r)
    for bot in [192,212]:
        path([bot,205,226],Y,r)
    # Right and bottom wall commitments via #226.
    m=(w-pt('.5'))*c-pt('2.5')*s-margin(203,226)
    for i,t,b in BLADES:
        core,xg,yd,ug=blade(i,t,b,r,w)
        vals=[]
        for z in onward(i+5):
            n=path(z,U,r)
            loss=dot(U,P[i])-r-(m-n-ug)
            assert big(loss,0),(i,z,loss)
            vals.append(loss.l)
            for bot in [192,212]:
                cases.append(core|set(z)|{bot,205,226})
        receipts.append(dict(first=i,routes=len(vals),incompatible_K=min(vals)))
    assert len(cases)==78
    return cases,receipts

TOP=[218,211,214,219,220,221,222,223,224,206,225,209,217]
endrows=[
 (73,[73,80,87,92,204,218],[122,131,140,149,158,167,176,185,196,228]),
 (79,[79,86,92,204,218],[124,133,142,151,160,169,178,187,198,230]),
 (85,[85,91,204,218],[125,134,143,152,161,170,179,188,199,231])]
def upper(case,w,r,sw=False):
    i,rise,stop=case;j=i+5
    main=list(range(i,j+1));top=TOP[:3] if sw else TOP
    labels=set(main+rise+stop+top)
    path(top,X,r);path(stop,X,r)
    if sw:
        labels.add(128)
        x218=P[128][0]+r-3 # if x128-x214 >=1
    else:x218=w-pt('12.5')
    assert len(top)==(3 if sw else 13)and len(stop)==10
    E=vec(bearing(i));F=perp(E);c,s=E[0],F[0]
    vmax=dot(F,(x218,w-pt('.5')))-run(rise,F,r)
    umin=(size(i)-s*vmax)/c+run(main,E,r)
    # Each end face, not just the incumbent one, must fail.
    seat=stop[0]
    xlim=w-pt('9.5');ylim=P[seat][1]-r
    v=shifted(dot(F,P[j]),r)
    residual={}
    for n in normals(j,seat,r):
        assert big(dot(n,E),0)
        if aliases(n,X):name='x'
        else:
            assert aliases(n,vec(bearing(j)))and sm(n[1],0)
            name='tilted'
        diff=dot(n,E)*umin+dot(n,F)*v+margin(j,seat)-dot(n,(xlim,ylim))
        assert big(diff,0),(j,seat,n,diff)
        residual[name]=diff.l
    assert (i!=73 or len(residual)==2)
    return labels,dict(start=i,switched=sw,face_shortfall_K=residual)

def bypass(w,r,sw=False):
    # A true second approach, free of #204, around the other wall.
    stem=[112,58,59,60,67,72,78]
    main=list(range(73,79))
    right=[123,132,141,150,159,168,177,186,197,229]
    top=[123,124,125,126,127,128,214 if sw else 219]
    path([109,110,111,112],Y,r);path([102,112],X,r)
    path(right,X,r);path(top[:-1]if sw else top,Y,r)
    labels=set(stem+main+right+top+[102,109,110,111])
    assert len(right)==10 and len(top)==7
    # In the switched case this calculation uses the VERTICAL branch
    # of #128 -> #214; the companion handles horizontal separation.
    u=vec(bearing(78));v=perp(u);c,s=u[0],v[0]
    vmin=dot(v,(pt('1.5'),pt('3.5')))+run(stem,v,r)
    vmax=dot(v,P[73])+r
    umin=(size(73)-s*vmax)/c+run(main,u,r)
    xlim=w-pt('9.5');ylim=w-pt('6.5')
    options=normals(78,123,r)
    assert len(options)==2 and any(aliases(z,v)for z in options) and any(aliases(z,X)for z in options)
    vx=vmin+margin(78,123)-dot(v,(xlim,ylim))
    xx=c*umin+s*vmin+margin(78,123)-xlim
    assert big(vx,0)and big(xx,0),(vx,xx)
    return labels,dict(start=112,switched=sw,face_shortfall_K=dict(x=xx.l,tilted=vx.l))

def switched(w,r):
    n=normals(214,128,r)
    assert len(n)==2 and any(aliases(k,X)for k in n) and any(aliases(k,neg(Y))for k in n)
    guards=[];labels=set()
    a,ar=bypass(w,r,True);labels.update(a);guards.append(ar)
    b,br=upper(endrows[1],w,r,True);labels.update(b);guards.append(br)
    assert 219 not in labels
    return labels,dict(slip_required_K=(1-P[128][0]+P[214][0]).l,cuts=guards)
def hits(cases):
    nodes=sorted(set.union(*cases))
    commons=set.intersection(*cases)
    pairs=[(i,j)for i,j in combinations(nodes,2)if all(i in d or j in d for d in cases)]
    return sorted(commons),pairs
def tier2(w,r):
    cases,lr=lower(w,r)
    uppercases=[upper(e,w,r)for e in endrows]+[bypass(w,r)]
    cases.extend(q for q,rp in uppercases)
    common,pairs=hits(cases)
    assert not common and pairs==[(203,219),(205,219),(219,226)],pairs
    both,bridge=switched(w,r)
    cases.append(both)
    assert hits(cases)==([],[])
    # Confirm this particular certificate family has transversal number
    # exactly three. That is not sufficiency for physical feasibility.
    three=[203,204,123]
    assert all(any(i in d for i in three)for d in cases)
    allroles=sorted(set.union(*cases))
    dr=max(abs(rat(raw[i][2])-bearing(i)).h for i in allroles)
    assert dr<scalar('.00000000001')
    return dict(W_K=w.h,r_K=r.h,roles=len(allroles),max_source_bearing_error_K=dr,
       lower=lr,upper=[rp for q,rp in uppercases],paired_hits_before_switch=pairs,
       switch=bridge,total_certificates=len(cases),transversal_number=3,
       example_transversal=three,labels=allroles)
def prove():
    goal=pt('15.799554977481999')
    e=pt('.000010')
    assert sm(goal*(1+e),'15.79972')
    assert sm(pt('.0137')+e*pt('1.415')*goal,'.014')
    e=pt('.000001')
    assert sm(goal*(1+e),'15.799571')
    assert sm(pt('.006')+e*pt('1.415')*goal,'.0061')
    return dict(source=source,K=K,
          disjoint=tier1(pt('15.799555'),pt('.0061')),
          disjoint_expanded=tier1(pt('15.799571'),pt('.0061')),
          coupled=tier2(pt('15.799555'),pt('.014')),
          coupled_expanded=tier2(pt('15.79972'),pt('.014')))
if __name__=='__main__':
    out=prove();print('Disjoint blades:',len(out['disjoint']['blades']),'larger chart:',out['coupled']['total_certificates'],'certificates; minimum hitting set',out['coupled']['transversal_number'])
    path=Path(sys.argv[1])/'proof.json';text=json.dumps(out,indent=2,sort_keys=True)+'\n'
    if '--write'in sys.argv:
        path.parent.mkdir(exist_ok=True,parents=True);path.write_text(text)
    else:assert path.read_text()==text

