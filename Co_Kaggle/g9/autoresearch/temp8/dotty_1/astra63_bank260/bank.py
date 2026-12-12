"""Two-arm corner-lean certificate. Only n260 from local submission_13.csv.
No numerical optimizer, no pose search. Coordinates measured from lower left.
All arithmetic for bounds is integer, including trig enclosures.
"""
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
source='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==source
raw=[]
with file.open()as f:
    for r in csv.DictReader(f):
        if r['n']=='260':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==260:break
assert len(raw)==260
W=pt('16.628523')
# All radii include a small allowance for the inscribed square transformation.
def box(i):
    x,y,_=raw[i];r=span('-.02101','.02101')
    if i==47:return rat(x)+span('-.03001','.03001'),rat(y)+span('-.06601','.06601')
    if i==46:return rat(x)+span('-.15','.15'),rat(y)+span('-.03001','.03001')
    return rat(x)+r,rat(y)+r
def X(i):return box(i)[0]
def Y(i):return box(i)[1]
def delta(i,j):return diff(box(j),box(i))
a=pt('.427661253'); c,s=cs(a);h=H(a);u=(c,s);v=(-s,c)
P=pt('.431446990')
A=pt('.468191975'); B=pt('.428524332');C,S=cs(A);m,n=cs(B)
leftrow=[143,142,140,23,24,25,26,27]
mainrow=[32,33,164,162,34,123,124,127]
rightrow=[37,38,131,135,130,39,166,171,50]
cross=[32,35,136,37]
T={i:a for i in leftrow+mainrow+rightrow}
T.update({i:P for i in rightrow[:4]})
T.update({9:A,15:A,22:B,35:pt('.428797817'),136:pt('.430440360'),
 46:span('.305','.33'),146:span('-.20','0'),47:span('0','.16'),
 153:span('-.095','-.086'),53:span('-.025','-.016'),101:span('-.02','-.012'),
 121:span('-.10','.10'),87:span('-.025','-.016'),108:span('-.025','-.016')})
for i in [92,93,94,102]:T[i]=span('-.02','.02')
flat=set()
def axis(i):
    if i not in T:flat.add(i)
    return T.get(i,pt(0))
def stack(seq,d):
    for i in seq:assert axis(i).l==axis(i).h==0
    for i,j in zip(seq,seq[1:]):
        z=delta(i,j)
        assert big(z[d],0) and sm(abs(z[1-d]),1)
def line(ctr,indices,d):
    # Common line must cut each role across parallel faces. d=0 horizontal.
    for j in indices:assert sm(abs(ctr-box(j)[1-d]),Q(axis(j))),(ctr,j,box(j))
    for i,j in zip(indices,indices[1:]):
        assert big(delta(i,j)[d],pt('.3'))
    # Its chord midpoint need not equal its center; for the small listed
    # slopes all offsets are <.11. The source vertex is beyond the chords.
def sat_check(i,j,choices,bear=None):
    g=delta(i,j); ai,aj=(axis(i),axis(j)) if bear is None else bear
    k=pt('.5')+H(ai-aj)
    for h,t in enumerate((ai,aj)):
        for f in [0,1]:
            z=dot(vec(t,f),g)
            assert big(z,-k),(i,j,h,f,z,k)
            if (h,f)not in choices:assert sm(z,k),(i,j,h,f,z,k)
def spread_path(seq,d):
    # Both possible physical separating squares retained, no prescribed face.
    t=pt(0)
    for i,j in zip(seq,seq[1:]):
        sat_check(i,j,{(0,d),(1,d)})
        g=delta(i,j);w=dot((-c,-s)if d else v,g)
        A1,A2=axis(i),axis(j);k=pt('.5')+H(A1-A2)
        def lo(b):
            C,S=cs(b-a);return ((k-S*w)/C).l
        t+=I(min(lo(A1),lo(A2)))
    return t
def guards():
    # Physical upright stacks.
    for seq in [[218,120,113,118,1,141,152,147],[216,59,56,57,58,52],
                [215,55,51],[154,100,244],[213,82,83,84],[207,103,104,105],
                [256,232,247,246]]:stack(seq,0)
    for seq in [[222,193,151,147],[52,86,107,240],[51,56,83,104,247],
                [228,210,211,218,225,201,223,200,219]]:stack(seq,1)
    # #143 lower vertex, #50 upper vertex, #50 left tip, #37 right tip
    line(X(143)-Q(a),[224,194,149,152],1)
    line(X(50)+Q(a),[89,170,248],1)
    line(Y(50)+Q(a),[53,121],0)
    line(Y(37)-Q(P),[101],0)
    assert big(X(143)-Q(a),6) and big(Y(143)-h,Y(152))
    assert sm(Y(50)+h,Y(89)) and big(X(50)-h,X(121)+pt('.1'))
    assert sm(X(37)+H(P),X(101)-pt('.1'))
    # Probe #53 below its center and #101 above its center.
    f=pt('.43')
    line(Y(53)-f,[52,53],0);line(Y(101)+f,[101,154],0)
    assert big(Y(50)+Q(a),Y(53))and sm(Y(37)-Q(P),Y(101))
    Xguard=(f+Y(50)+Q(a)-Y(53))*cs('.016')[1]/cs('.016')[0]+1/cs('.016')[0]-1
    Yguard=(f+Y(101)-Y(37)+Q(P))*cs('.012')[1]/cs('.012')[0]+1/cs('.012')[0]-1
    # Lower limit on x50-(8+h), W-(4+H(P)+x37).
    assert big(Xguard,'.0072') and big(Yguard,'.0052'),(Xguard,Yguard)
    # #127->#52 via its own v or via the upright upper stack.
    sat_check(127,52,{(0,1),(1,1)})
    assert big(X(127),pt('5.5')+(pt('.5')+h)*(1-c)/s)
    # #147->#146, #146->#32, #143->#146.
    for b in step(0,'.2','.002'):
        sat_check(147,146,{(0,1),(1,1)},(pt(0),-b))
        sat_check(146,32,{(0,1)},(-b,a))
        sat_check(143,146,{(1,0)},(a,-b))
    # #47's y bound uses x=min(4,x47+q), through four aligned units.
    # At exactly 4 take a one-sided limit from below.
    assert big(X(47)+Q(axis(47)),pt('3.8'))
    for i in [57,84,105,246]:
        assert sm(X(i),pt('3.8')) and big(Y(i),Y(47)+H(axis(47)))
    # West elbow and both mixed tilts.
    sat_check(219,9,{(1,0)})
    sat_check(9,15,{(0,0),(1,0)})
    sat_check(15,22,{(0,0),(1,0)})
    assert big(dot(diff(vec(A),vec(B)),delta(15,22)),0)
    # y separation #22→#51 also excluded using actual upper stack, not
    # by assuming that #51's x coincides with any neighboring square.
    sat_check(22,51,{(0,1),(1,1)})
    assert sm(W-pt('4.5')-Y(22),pt('.5')+H(B))
    for d in step(0,'.16','.001'):
        sat_check(22,47,{(0,0),(1,0),(1,1)},(B,d))
        cd,sd=cs(d)
        ytop=W-4-H(d)+sd/cd*hi(0,X(47)+Q(d)-4)
        assert sm(cd*(ytop-Y(22))-sd*(X(47)-X(22)),pt('.5')+H(B-d))
        assert big(dot(diff(vec(B),vec(d)),delta(22,47)),0)
        sat_check(27,47,{(0,1),(1,1)},(a,d))
        cd,sd=cs(d)
        assert big(X(27)-X(47),(pt('.5')+H(a-d))*(cd-c)/cs(a-d)[1])
        sat_check(47,46,{(0,0),(1,0)},(d,T[46]))
        assert big(dot(diff(vec(d),vec(T[46])),delta(47,46)),0)
        if big(d,'.089'):
            sat_check(51,47,{(0,0),(1,0)},(pt(0),d))
            assert big((pt('.5')+H(d))*(1-cd),sd*(Y(47)-Y(51)))
    # At larger b a full off-centre cut across the eight units on the right.
    b=span('.137','.2')
    probe=Y(146)+Q(b)
    line(probe,[92,93,94,102,175,174,254],0)
    assert big(X(153),X(146)+H(b)+pt('.1'))
    assert big(probe,Y(153))and sm(pt('.02001')+Q(b),Q(axis(153)))
    assert big(1/cs('.086')[0],pt('1.0037'))
    # If y146-y153>.02001, cut instead through #153's right corner;
    # then y153<=y146-.02001. Check both choices of separating face.
    g=-T[153]; dg=delta(146,153)
    sat_check(146,153,{(0,0),(1,0)},(-b,-g))
    assert sm(abs(dg[1]),dg[0]*cs(g)[1])
    y153cap=I(Y(153).l,(Y(146)-pt('.02001')).h)
    line(y153cap+Q(g),[92,93,94,102,175,174,254],0)
    assert big(X(92),X(153)+H(g)+pt('.1'))
    # derivative of h(g)+.5 sec(g) -(q(b)+.02001)tan(g) is positive
    cg,sg=cs(g)
    assert big(Q(g)*cg*cg+sg/2,Q(b)+pt('.02001'))
    return Xguard,Yguard

def right():
    Xg,Yg=guards()
    D=spread_path(cross,0)-3;E=spread_path(rightrow,1)-8
    assert spread_path(leftrow,1).l>=7*K and spread_path(mainrow,1).l>=7*K
    V127=c*(W-pt('3.5'))-s*pt('5.5')-(pt('.5')+h)
    V50=c*(W-3-h)-s*(8+h+I(Xg.l))
    V37=V50-8-E
    U37=(W-4-H(P)-I(Yg.l)+s*V37)/c
    U32=U37-3-D
    V32=V127-7
    y=s*U32+c*V32-h; x=c*U32-s*V32-Q(a)
    def f(b):
        cb,sb=cs(b)
        assert big(c*cb-s*sb,0) and big(s*cb+c*sb,0)
        return cb*(y-4)+sb*(x-8)-1
    more=[f(b).h for b in step(0,'.137','.0001')]
    assert max(more)<0,(D,E,Xg,Yg,max(more))
    # At b=0 the right arm alone extends affinely to a larger W; neither
    # the #22-#51 west-elbow nor other west-only conditions are needed.
    Wflat=pt('16.663805')
    flat=f(pt(0))+(Wflat-W)*(s/c*(1+s*c)+c*c)
    assert sm(flat,0)
    return dict(flat_cap=Wflat.l,flat_cap_deficit=-flat.h,cross_extra=D.l,right_extra=E.l,X50_extra=Xg.l,Y37_extra=Yg.l,
        flat_b_deficit=-f(pt(0)).h,b_bins=len(more),b_deficit=-max(more))
def close(link):
    # Even if the shoulder shifts, the next role #127 must fit.
    sat_check(46,127,{(0,0),(1,0)})
    assert big(dot(diff(vec(T[46]),u),delta(46,127)),0)
    sat_check(127,53,{(0,0),(1,1)})
    sat_check(53,87,{(0,1),(1,1)})
    sat_check(87,108,{(0,1),(1,1)})
    sat_check(108,245,{(0,1),(1,1)})
    assert big(Y(46),'11.975')
    assert big(Q(T[46]),'.30')
    # min possible y gaps using each of the remaining faces
    def rise(i,j,other):
        vals=[]
        for t in step('.016','.025','.00005'):
            ct,st=cs(t)
            Tj=t+other
            vals.append(((pt('.5')+H(Tj)-st*(X(j)-X(i)))/ct).l)
        return I(min(vals))
    base=rise(127,53,a)
    top=rise(108,245,0)
    mid=sum(1-cs('.025')[1]*abs(X(j)-X(i))for i,j in [(53,87),(87,108)])
    ycap=I((W-pt('.5')-base-top-mid).h)
    # If separating #127-53 on the u127 axis above ycap, x127 is lower.
    xalt=I((X(53)+(s*(Y(53)-ycap)-pt('.5')-H(a+pt('.016')))/c).h)
    out=[];extra=[]
    for e in step('.305','.33','.0001'):
        ce,se=cs(e)
        def xneed(y):
            return link+pt('.30')*(e-pt('.305'))+(pt('.5')+H(a-e)+se*(pt('11.975')-y))/ce
        out.append(xneed(ycap).l)
        extra.append(xneed(Y(127)).l)
    assert min(out)>X(127).h and min(extra)>xalt.h,(min(out),X(127),min(extra),xalt)
    return dict(ycap127=ycap.h,bins=len(out),need_x127=min(out),max_x127=X(127).h,
        above_cap_need_x127=min(extra),above_cap_max_x127=xalt.h)

def west():
    # b has been forced clockwise above .137. Width available to #143
    # decreases as its y approaches 4+h: solve for x143 at that minimum
    # y, given x143 grows with slope c/s and x limit with slope tan(b).
    values=[]
    for b in step('.137','.2','.0001'):
        cb,sb=cs(b)
        x=W-8-H(b)-pt('.0037')
        y=4+(pt('.5')+sb*(8-x))/cb
        assert sm(sb/cb,c/s)
        # Second case: #153 cut is at least as restrictive on x146-tan(b)y146.
        g=pt('.086');cg,sg=cs(g)
        alt=W-7-H(g)-(pt('.5')+H(b-g)-sg*pt('.02001'))/cg
        assert sm(alt+sb/cb*(y-Y(153)-pt('.02001')),x)
        values.append((x+(sb*(4+h-y)-pt('.5')-H(a+b))/cb).h)
    cap=I(max(values))
    U922=C+9*S+2+H(A-B)
    V222=(W-pt('4.5'))*m-pt('2.5')*n-pt('.5')-H(B)
    U222=(U922-cs(A-B)[1]*V222)/cs(A-B)[0]
    cuts=[];moves=[];links=[]
    def shoulder(d):
        cd,sd=cs(d)
        tangent=sd/cd
        assert sm(tangent,n/m) and sm(tangent,s/c)
        Umin=U222+pt('.5')+H(B-d)
        Ybase=W-4-H(d)
        Xbase=(Umin-n*Ybase)/m
        if big(d,'.089'):
            Xbase=hi(3+H(d),Xbase)
        eta=hi(0,Xbase+Q(d)-4)*tangent
        Y47=Ybase+eta;X47=Xbase-eta*n/m
        V27=c*Y47-s*X47-pt('.5')-H(a-d)
        x143=(c*(4+h)+7-V27)/s
        # The small-d interval uses Umin alone, not the x>=3+h(d) arm.
        x46=X47+tangent*(Y47-pt('12.036'))+(pt('.5')+H(pt('.305')-d))/cd
        return x143,x46,x46+tangent*pt('.061')
    for d in step(0,'.036','.00003'):
        x143,x46,joint=shoulder(d); moves.append(x46.l);links.append(joint.l)
    for d in step('.036','.16','.00005'):
        x143,x46,_=shoulder(d);cuts.append(x143.l)
    assert min(cuts)>cap.h,(min(cuts),cap.h)
    assert min(moves)>scalar('4.688'),min(moves)
    closure=close(I(min(links)))
    return dict(b_bins=len(values),cap143=cap.h,d_bins_large=len(cuts),
        floor143=min(cuts),contradiction=min(cuts)-cap.h,d_bins_small=len(moves),
        floor46=min(moves),linked_46_127=closure,forced46_shift=min(moves)-rat(raw[46][0]).h)
def prove():
    out=dict(integer_scale=K,source=source,width_cap=W.h,material='16.628520939839933',
        b_split='0.137',d_split='0.036',right=right(),west=west())
    out['flat']=sorted(flat)
    out['active_labels']=sorted(flat|set(T))
    out['active_count']=len(out['active_labels'])
    out['angle_intervals']={str(i):[t.l,t.h]for i,t in sorted(T.items())}
    return out
if __name__=='__main__':
    out=prove(); s1=json.dumps(out,sort_keys=True,indent=2)+'\n'
    f=Path(sys.argv[1])/'proof.json'
    if '--write'in sys.argv:
        f.parent.mkdir(exist_ok=True,parents=True);f.write_text(s1)
    else:assert f.read_text()==s1
    print({k:v1 for k,v1 in out.items()if k in ['right','west','active_count']})

