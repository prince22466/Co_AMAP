"""Independent finite shell-capacity certificates. Run from temp8; see README.md."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import tempfile
from decimal import Decimal as D, localcontext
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


import subprocess
M=10**7
def tr(c,s):
    den=c*c+s*s
    mag=lambda x: math.isqrt(M*M*x*x//den)
    return mag(c),mag(s)*(-1 if s<0 else 1)
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def floor(z):return z.l*M//K
def cones(taper=160,base=80000):
    # 1e-8 rad units: deliberately overshoot pi/4
    m=100000000
    out=[];lo=0;limit=78539817
    while lo<limit:
        hi=min(limit,lo+2*(base+taper*min(lo,limit-lo)//1000))
        c,s=cs(rat(F(lo+hi,2*m)));q=floor(pt(1)/(2*H(rat(F(hi-lo,2*m)))))
        out.extend([(rnd(c),sign*rnd(s),q)for sign in (1,-1)])
        lo=hi
    return out
def inp(step=200000,anchor=157731700,shared=True,wide=157781800,add=None,parts=2,held=9996000,shift=40000):
    ang=cones()if add is None else add.copy()
    m=len(ang)
    ang+=[(*tr(1,0),held),(*tr(1,1),held)]
    if parts==2:
        pt=[(i*M+shift,j*M+shift,m)for i in range(-5,5)for j in range(-5,5)]
        if shared:pt.append((5*M+shift,5*M+shift,m))
    else:
        pt=[(i*M,j*M,m)for i in range(-4,5)for j in range(-4,5)]
    def half(t):return math.isqrt(t*t//2)*(-1 if t<0 else 1)
    for sign,depth in [(1,6),(-1,7 if parts==2 else 6)]:
        for i in range(depth):
            for j in range(depth-i):
                x=sign*half(anchor-(i+j+1)*M)
                y=half((i-j)*M)
                pt.extend([(x,y,m+1),(y,x,m+1)])
    ret=[(len(ang),m,len(pt),half(wide)+1,step,parts),*ang,*pt]
    return '\n'.join(' '.join(map(str,row))for row in ret)+'\n'

# Certify a bracket for pi/2: alternating atan via Machin's identity.
def atan(q):
    z=sum((F((-1)**k,q**(2*k+1)*(2*k+1)) for k in range(24)),F(0))
    return rat(z)+I(0,rat(F(1,49*q**49)).h)
pi2=8*atan(5)-2*atan(239)
assert sm(abs(pi2-pt("1.570796326794896619231322")),".000000000000000000000015")

assert sm(pi2/2,'.78539817')
assert F(9996,10000)*(1+F(1,10000))+F(2,10000)*F(141422,100000)<1
assert 141422**2>2*10**10
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
      'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
      'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
      'dotty_1/astra63_shell233/phase/assembly_227_15.77317.csv':'0333e0ccfcb603545e027df7d34242e8ddffea0124f2b6ee2263166067087479',
      'dotty_1/astra63_shell233/coupled/assembly_227_15.77317.csv':'5b80a4fb2e45a415d00bd4e6484af2e373adebcc6ca7d6fc50c94f93c3679e87'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else "autoresearch/temp8/"+k if k.startswith("dotty_1/") and not Path(k).is_file() else k)==v for k,v in pins.items())
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert



def solve(exe,name,opts):
    data=inp(**opts)
    n,m,f,T,slab,parts=map(int,data.splitlines()[0].split())
    assert m==56 and n==m+2
    P=subprocess.run([exe],input=data,capture_output=True,text=True)
    assert not P.stderr,P.stderr
    groups={}
    for line in P.stdout.splitlines():
        t,*vals=line.split();groups.setdefault(t,[]).append(list(map(int,vals)))
    count,mn=groups['N'][0]
    assert sum(v[1] for v in groups['A'])==count
    out=dict(held=f,parameters=opts,scale=M,parts=parts,orientations=m,
             input_sha=hashlib.sha256(data.encode()).hexdigest(),
             output_sha=hashlib.sha256(P.stdout.encode()).hexdigest(),table=groups)
    if name=='wide_control':
        assert P.returncode==3 and groups['P'][-1][1]>0
        out.update(cap=None,status='not excluded')
        return out
    assert P.returncode==0 and groups['P'][-1][1]==0
    if f==199:
        assert len(groups['P'])==15
        cap=f+2*14
    else:
        assert len(groups['P'])==16
        pairs,live,deficit=groups['T'][0]
        assert pairs==groups['P'][14][1]**2 and live==0 and deficit<0
        cap=f+15+14
        if parts==4:
            assert f==165 and [z for z,w,d in groups['C']]==[1,2,3,4]
            assert all(d==30*M for z,w,d in groups['C'])
            # Every 15 followed cyclically by a 15 with only 14s between is barred.
            # Therefore each 15 requires a distinct <=13 before the next 15.
            cap=f+4*14
    out.update(status='upper',cap=cap)
    return out

def control221(path,anchor):
    # Closed-form, no optimizer. Four 7-rank stairs, integral 9x9 central core,
    # four shared corners and six half-pitch spacers per face.
    with localcontext() as ctx:
        ctx.prec=55
        d=D('.5').sqrt();C=D(anchor)
        p=[(D(i),D(j),'-0.7853981633974483') for i in range(-4,5) for j in range(-4,5)]
        for s in (-1,1):
            for i in range(7):
                for j in range(7-i):
                    x=s*(C-i-j-1)*d;y=(i-j)*d
                    p.extend([(x,y,'0'),(y,x,'0')])
            for t in range(-5,6,2):
                x=D(5*s);y=t*d
                p.extend([(x,y,'-0.7853981633974483'),(y,x,'-0.7853981633974483')])
            for t in (-1,1):
                p.append((D(5*s),D(5*t),'-0.7853981633974483'))
        def pad(x):return format((x+C/2)*D('1.00000025')+D('.000001'),'.17f')
        q=[(pad((x-y)*d),pad((x+y)*d),a) for x,y,a in p]
    assert len(q)==221
    with path.open('w',newline='')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('n','square_id','x','y','angle'))
        for i,row in enumerate(q):w.writerow([len(q),i,*row])
    return path

def physical(path,n,width,opts,centered=False):
    with open(path)as f:
        q=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)if r['n']==str(n)]
    assert len(q)==n
    data=inp(**opts).splitlines()
    a,m,h,_,_,parts=map(int,data[0].split())
    anchors=[tuple(map(int,r.split()))for r in data[1+a:]]
    d=I(math.isqrt(K*K//2),math.isqrt(K*K//2)+1)
    pts=[];clear=2*K;wall=2*K
    for x,y,b in q:
        x,y,b=map(rat,(x,y,b));c,s=cs(b);r=(c+abs(s))/2
        if not centered:
            wall=min(wall,(x-r).l,(y-r).l,(pt(width)-x-r).l,(pt(width)-y-r).l)
            x=x-pt(width)/2;y=y-pt(width)/2
        pts.append((x,y,c,s,(x+y)*d,(y-x)*d,b))
    # Every nominal register must be paid by a unique actual pose.
    assigned=set(); maxerr=0
    for x,y,b in anchors:
        hits=[]
        for i,p in enumerate(pts):
            du=abs(p[4]-rat(F(x,M)));dv=abs(p[5]-rat(F(y,M)))
            db=abs(abs(p[6])-(pi2/2 if b==m else pt(0)))
            if max(du.h,dv.h,db.h)<scalar('.00009'):
                hits.append(i);maxerr=max(maxerr,du.h,dv.h,db.h)
        assert len(hits)==1 and hits[0]not in assigned,(hits,x,y,b)
        assigned.add(hits[0])
    assert len(assigned)==h
    z=dict(n=n,paid=len(assigned),register_error_scaled=maxerr,K=K,sha=sha(path))
    if not centered:
        # Interval SAT, all unordered pairs on exact written strings.
        for i,(x,y,c,s,*_) in enumerate(pts):
            for u,v,r,t,*_ in pts[:i]:
                du=x-u;dv=y-v
                rad=(1+abs(c*r+s*t)+abs(c*t-s*r))/2
                gap=max(abs(du*c+dv*s).l,abs(dv*c-du*s).l,
                        abs(du*r+dv*t).l,abs(dv*r-du*t).l)-rad.h
                clear=min(clear,gap)
        assert min(wall,clear)>scalar('.0000001'),(wall,clear)
        z.update(min_wall_scaled=wall,min_SAT_scaled=clear,pairs=n*(n-1)//2)
    routes=audit(q)
    assert len(routes)==4 and all(v['why']=='ok' and F(v['side'])<F(width) for v in routes.values())
    z['v20']=routes
    return z

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    cases={
      'shared':dict(shared=True,anchor=157731700,wide=157781800,shift=40000),
      'free_tip':dict(shared=False,anchor=157731700,wide=157781800,shift=40000),
      'centered':dict(parts=4,anchor=157731700,wide=157731800),
      'free_stretch':dict(shared=False,anchor=157581700,wide=157581800,shift=150000),
      'center_stretch':dict(parts=4,anchor=157581700,wide=157581800),
      'wide_control':dict(parts=4,anchor=157781800,wide=157781800)}
    with tempfile.TemporaryDirectory(dir=out)as tmp:
        exe=Path(tmp)/'check'
        subprocess.run(['g++','-std=c++17','-O3',str(here/'check.cpp'),'-o',str(exe)],check=True)
        proof={k:solve(exe,k,v)for k,v in cases.items()}
    for k,r in proof.items():print(k,r['held'],r['cap'],r['table'].get('C'))
    # Sanity: the two shifted nominal negative depth-7 registers really
    # permit the 10x10 shifted core at C (not already impossible).
    for k in ('free_tip','free_stretch'):
        c=cases[k]['anchor'];s=cases[k]['shift']
        assert 2*(55*M//10-s)**2<(c-8*M)**2
        assert 2*(45*M//10+s)**2<(c-7*M)**2
        assert 2*(11*M+2*s)**2<c*c
    controls={}
    for tag in ('phase','coupled'):
        path=here.parent/'astra63_shell233'/tag/'assembly_227_15.77317.csv'
        controls[tag]=physical(path,227,'15.773174593052038',cases['shared'])
    for tag,anchor,width in [('centered','15.773168','15.773174593052038'),('center_stretch','15.758168','15.758174593052038')]:
        path=control221(out/(tag+'_221.csv'),anchor)
        controls[tag]=physical(path,221,width,cases[tag])
    controls['wide_control']=physical(source_csv,233,'15.778180',cases['wide_control'],True)
    result=dict(pins=pins,proof=proof,controls=controls,cpp=sha(here/'check.cpp'),python=sha(here/'replay.py'))
    path=out/'proof.json';path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(sha(path))
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else here)

