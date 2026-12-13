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
source='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
file=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
assert hashlib.sha256(file.read_bytes()).hexdigest()==source
raw=[]
with file.open()as f:
    for r in csv.DictReader(f):
        if r['n']=='83':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==83:break
assert len(raw)==83
L=pt('9.63475764863109')
W=pt('9.635');r=pt('.046')
P=[(rat(x)+L/2,rat(y)+L/2)for x,y,t in raw]
A=pt(raw[53][2]);B=pt(raw[71][2])
TL=list(range(6));fixed=TL+[21,22,23,52,80,81]
assert all(pt(raw[i][2]).l==0 for i in fixed)
assert all(pt(raw[i][2]).l==A.l for i in [53,61,62,70])
assert all(pt(raw[i][2]).l==B.l for i in [71,79])
band=span('.735','.830')
def dx(i,j):return diff(P[j],P[i])
def widen(z,amount):return I(z.l-pt(amount).h,z.h+pt(amount).h)
def positive(z):assert big(z,0),z
def negative(z):assert sm(z,0),z
def subtest(w,phi):
    c,s=cs(A);m,n=cs(B);cp,sp=cs(phi)
    X=w-2-s-(9-(w-3)*s)/c
    Y=w-3-(9-(w-3)*m)/n
    side=X*sp+Y*cp-1
    end=(c+s)*(w-1)-c-2*s-9-2*H(phi-A)+cs(phi-A)[1]*cp*Y
    return side,end
def cover():
    # Cover all center boxes outside the tip by retained inscribed disks.
    # Rounding outwards at box endpoints. Each exclusion uses just one label.
    q=[(pt('.5').l,pt('.5').l,(W-pt('.5')).h,(W-pt('.5')).h)]
    box=[scalar(u)for u in ['7.82','7.84','8.82','9.03']]
    x,y,X,Y=box
    used={};inside=0;worst=0
    while q:
        i,j,h,k=q.pop()
        if x<=i and y<=j and h<=X and k<=Y:
            inside+=1;continue
        for n,(a,b)in enumerate(P[:82]):
            d=max(abs(i-a.h),abs(h-a.l))**2+max(abs(j-b.h),abs(k-b.l))**2
            if d<(K-r.h)**2:
                worst=max(d,worst);used[n]=used.get(n,0)+1;break
        else:
            assert h-i>10**10,(i,j,h,k)
            u=(i+h)//2;v=(j+k)//2
            q.extend([(i,j,u,v),(u,j,h,v),(i,v,u,k),(u,v,h,k)])
    for n,signs in [(80,(1,-1)),(81,(-1,1)),(52,(-1,-1)),(61,(1,1))]:
        for z,sg in enumerate(signs):
            d=(I(box[z],box[z+2])-P[n][z])*sg
            positive(d-r)
    return dict(blocked=sum(used.values()),inside=inside,box=box,
                margin_squared_K2=(K-r.h)**2-worst)
def chord(i,a):
    # Seven whole interior chords on one line, two parallel half-chords.
    # Offsets are relative to the first center to avoid cancellation.
    m=[dot(vec(a,1),dx(i,k))for k in range(i,i+9)]
    v0=(min(z.l for z in m[1:-1])+max(z.h for z in m[1:-1]))//2
    bound=max(abs(z-I(v0)).h for z in m[1:-1])+r.h
    assert bound<scalar('.2071')
    for k in [0,8]:negative(abs(m[k]-I(v0))+r-pt('.5'))
    for k in range(i,i+8):
        positive(dot(vec(a),dx(k,k+1))-2*r-pt('.85'))
    return bound
def axis_pair(i,j,ai,aj,allow):
    # Verify all omitted signed SAT faces are impossible for this displacement.
    d=dx(i,j);h=pt('.5')+H(ai-aj)
    for k,t in enumerate((ai,aj)):
        for f in [0,1]:
            z=widen(dot(vec(t,f),d),2*r)
            for sign in [-1,1]:
                if (k,f,sign)not in allow:
                    assert sm(sign*z,h),(i,j,ai,aj,k,f,sign,z,h)
def edge(a):
    # Use a common angular interval here, not the same angle for both runs.
    axis_pair(23,62,pt(0),a,{(0,1,1)})
    axis_pair(22,71,pt(0),a,{(1,0,1)})
    axis_pair(70,80,a,pt(0),{(0,0,1)})
    axis_pair(79,81,a,pt(0),{(0,0,1),(1,0,1)})
    axis_pair(5,70,pt(0),a,{(1,1,-1)})
    assert big(H(a),'.704')
    # If two adjacent bearings differ by <.095 rad and |dU|<=.45,
    # neither transverse face fits and a v-face from either square costs
    # >=1 in the common V direction. (1-cos t)/sin t=tan(t/2)<.10.
    for i,j in [(79,61),(61,70)]:
        u=abs(dot(vec(a),dx(i,j)))+2*r
        assert sm(u,'.45'),(i,j,a,u)
        positive(dot(vec(a,1),dx(i,j))-2*r)
    # Use #61's frame for both transverse steps. In A's frame the
    # contrary axial branch bounds dV, and we must still budget the dU
    # projection when converting from A to the freely chosen #61 angle.
    c,s=cs(a);du=widen(dot(vec(a),dx(79,70)),2*r)
    cross=c*pt('1.56')+s*pt('1.931')-pt('.5')-du*cs(band-a)[1]
    assert sm(cross,2),cross
    # Every possible center vector in the five-sided pocket is forbidden:
    # distance to square #61 from the incoming inscribed-disk center <1/2.
    pts=[(0,0),('1.135',0),('1.135','.188'),('.693','.630'),(0,'.630')]
    worst=0
    for p0,q0 in pts:
        x0,y0=pt(p0),pt(q0)
        z=sum(hi(0,abs(dot(vec(a,k),(x0,y0)))-pt('.5')).h**2 for k in (0,1))
        worst=max(worst,z)
    assert worst<(K//2)**2,worst
    return worst
def check():
    # Upright anchor stacks.
    for i,j,k in [(21,22,0),(21,23,1)]+[(i,i+1,0)for i in range(5)]:
        d=dx(i,j)
        assert big(d[k],2*r) and sm(abs(d[1-k])+2*r,1)
    # A line offset <=.2071 cuts any unit square along length >=1.
    assert 2*scalar('.7071')**2<K**2
    # Possible axial bypass at #79 is inconsistent with two transverse steps.
    assert scalar('5.931')**2+scalar('6.075')**2<scalar('8.5')**2
    assert scalar('1.560')**2+scalar('1.931')**2<scalar('2.5')**2
    assert sm(cs('.0475')[1]/cs('.0475')[0],'.1')
    assert sm(W-1-pt('.2928')-P[61][0]+r,'1.135')
    assert sm(W-1-pt('.2928')-P[61][1]+r,'.630')
    assert sm(2*(W-1)-1-sum(P[61])+pt('1.415')*r,'1.323')
    steps=list(step('.735','.830','.0005'))
    clearance=max(edge(a)for a in steps)
    bounds=[max(chord(i,a)for a in steps)for i in [62,71]]
    return dict(bins=len(steps),maximum_K2=clearance,offset_K=bounds)
def budget(w,x,y):
    # Bernstein positivity of the quartic for the x bound, on [0,1].
    # Ordinary coefficients a_k -> degree-4 Bernstein coefficients.
    D=F(w)-3;T=F(w)-2-F(x)
    a=[81-T*T,-18*D+2*T,D*D+T*T-1,-2*T,F(1)]
    b=[sum(a[k]*F(math.comb(i,k),math.comb(4,k))for k in range(i+1))for i in range(5)]
    def prove(b):
        if min(b)>0:return 1
        assert max(b)>0
        tri=[b]
        while len(tri[-1])>1:
            z=tri[-1];tri.append([(s+t)/2 for s,t in zip(z,z[1:])])
        return prove([z[0]for z in tri])+prove([z[-1]for z in tri[::-1]])
    assert 0<D<9 and T>1
    assert (D-F(y))**2<81-D*D
    return dict(width=w,X=x,Y=y,radius_squared=str(F(x)**2+F(y)**2),leaves=prove(b))
def squeeze():
    # At source widths, the side constraint confines phi to [.9,1.07].
    # Using saturated chain caps only, phi cannot be a third grain-aligned pose.
    X,Y=pt('.83624'),pt('.55415')
    for phi,sign in [(pt('.9'),1),(pt('1.07'),-1)]:
        cp,sp=cs(phi)
        positive(sign*(cp*X-sp*Y))
        negative(X*sp+Y*cp-1)
    # A and B now fixed at admitted values for the sharp end bracket.
    axis_pair(23,53,pt(0),A,{(1,0,1)})
    chord(53,A)
    c,s=cs(A)
    v61=widen(dot(vec(A,1),P[61]),r)
    spanphi=span('.9','1.07');cp,sp=cs(spanphi)
    # Requirement v_A82 < v_A61. z=u_phi dot(p,q) in [.5,1],
    # z'=sin(phi)p-cos(phi)q in [.5-cp*Y, sp*X-.5].
    # Monotone sine/cosine on the stated interval.
    x=span('8.63475764863108','8.63475764863109')
    z=span('.5','1');zp=I((pt('.5')-cp*Y).l,(sp*X-pt('.5')).h)
    cd,sd=cs(spanphi-A)
    deltaV=(c-s)*x+cd*zp-sd*z-v61
    assert sm(deltaV,0) and big(deltaV,-1)
    vphi=zp+cp*(x-P[61][1])-sp*(x-P[61][0])
    assert sm(widen(vphi,r),0) and big(widen(vphi,r),-1)
    # Both inequalities improve monotonically with width. Upper-bound
    # candidate boxes at any smaller width by embedding in the checked box.
    # Side derivative for phi<=.940247532 is positive; central derivative
    # is -cos(delta)+sin(delta)+Y*cos(2*phi-A), negative on whole bracket.
    m,n=cs(B); X0=L-2-s-(9-(L-3)*s)/c
    Y0=L-3-(9-(L-3)*m)/n
    cp0,sp0=cs('.940247532')
    positive(X0*cp0-Y0*sp0)
    negative(-cd+sd+Y0*cs(2*spanphi-A)[0])
    lo=pt('.9402475318905'); high=pt('.9402475318912')
    negative(subtest(L,lo)[0]);negative(subtest(L,high)[1])
    split=pt('.94024753189112455')
    side,tip=subtest(pt('9.63475764863108'),split)
    negative(side);negative(tip)
    return dict(lower='9.63475764863108',split_K=split.l,max_side_K=side.h,max_tip_K=tip.h,
                at_S13_rounded_side_phi_rad_K=[lo.l,high.h])
def prove():
    # Derive the aperture upper bounds independently over both chain angles.
    cases=[budget(*z)for z in [
        ('9.635','.83624','.55415'),('9.63386','.833991','.551764'),
        ('9.629758','.825916','.543191'),('9.561001','.691462','.400379')]]
    for z in cases[1:]:assert F(z['radius_squared'])<1
    # Allow all independently perturbed nominal bearings through inscribing.
    assert sm(pt('9.62975764863109')*pt('1.0004'),'9.63386')
    assert sm(pt('.040')+pt('.0004')*pt('1.415')*W,r)
    return dict(K=K,source=source,cover=cover(),guards=check(),bounds=cases,sharp=squeeze())
if __name__=='__main__':
    proof=prove()
    path=Path(sys.argv[1])/'proof.json';s1=json.dumps(proof,indent=2,sort_keys=True)+'\n'
    if '--write'in sys.argv:
        path.parent.mkdir(exist_ok=True,parents=True);path.write_text(s1)
    else:assert path.read_text()==s1
    print(proof)

