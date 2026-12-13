"""n190: off-menu carrier proof. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',


}
assert all(sha(k)==v for k,v in pins.items())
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




def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l





def physical(rows,w):
    n=len(rows)
    A=[tuple(map(rat,t))for t in rows]
    gap=10*K
    for i,t in enumerate(A):
        for j in range(i):gap=min(gap,distance(t,A[j])[0])
    wall=min((pt(w)/2-H(a)-abs(t)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)

import math,itertools,collections
def controls():
    C=13.991990
    root=[]
    for a,b in itertools.product([-1,1],repeat=2):
        for i,j in itertools.product(range(7),repeat=2):
            if i+j>7 or(a>0 and i==6)or(b>0 and j==6):continue
            root.append((a*(C/2-.5-i),b*(C/2-.5-j),0.))
    assert len(root)==128
    root.extend(((i+j)/math.sqrt(2),(i-j)/math.sqrt(2),math.pi/4)for i,j in itertools.product(range(-3,4),repeat=2))
    def write(A):
        return [(repr(x*1.0000002),repr(y*1.0000002),repr(t))for x,y,t in A]
    seed=[(a*4.6,b*4.6,b*math.atan(1/3))for a,b in itertools.product([-1,1],repeat=2)]
    free=[(5.5,0,.24),(-5.5,-1,-.44),(-2.2,5.5,.515)]
    paid=seed+free
    control=[(x,y,0.)for x,y,t in paid]
    def pose(p):return tuple(rat(repr(v))for v in p)
    dropped=[i for i,p in enumerate(root)if any(distance(pose(p),pose(q))[0]<0 for q in paid+control)]
    kept=[p for j,p in enumerate(root)if j not in dropped]
    assert len(kept)+len(paid)==len(kept)+len(control)
    return dict(nominal=C,removed=dropped,zero=physical(write(root),'13.992'),paid=physical(write(kept+paid),'13.992'),
                axial=physical(write(kept+control),'13.992'))


import numpy as np
from fractions import Fraction as F
def pricegrid(w):
    assert len(w)==1260 and all(isinstance(z,int) and 0<=z<=2*10**9 for z in w)
    u,v=np.meshgrid(np.arange(-69,70),np.arange(-69,70),indexing='ij')
    a,b=np.maximum(abs(u),abs(v)),np.minimum(abs(u),abs(v))
    key=(a//2)*(a//2+1)//2+b//2+(a%2)*630
    W=np.where((a+b)%2==0,np.array(w,dtype=np.int64)[key],0)
    return u,v,W
def exact_menu(W):
    result=[]
    p,q=np.meshgrid(np.arange(-241,242),np.arange(-241,242))
    for c,d,h,lim in [(1,0,2,32),(4,3,12,791),(4,-3,12,791),(1,1,3,63)]:
        live=(np.maximum(abs(c*p-d*q),abs(d*p+c*q))<=lim)
        a,b=p[live],q[live]
        def tab(s):
            t=np.arange(-69 if s else -68,70,2)
            x,y=np.meshgrid(t,t,indexing='ij')
            z=np.zeros((1111,1111),dtype=np.int64)
            # No two points coincide in the transformed plane.
            # Pack the point count above the price so a clipped
            # 25-position window is recognized and not undercharged.
            z[555+c*x+d*y,555+c*y-d*x]=W[x+69,y+69]+10**11
            z=z.cumsum(axis=0).cumsum(axis=1)
            def amount(u,v):
                i=555+2*a+u;j=555+2*b+v
                d=2*h;g=d+1
                assert i.min()>=g and j.min()>=g and i.max()+d<1111 and j.max()+d<1111
                return z[i+d,j+d]-z[i-g,j+d]-z[i+d,j-g]+z[i-g,j-g]
            D=(-1,1) if s and (c+d)%2 else (0,)
            costs=[amount(i,j)for i,j in itertools.product(D,repeat=2)]
            if (c,d)!=(1,1):
                return np.minimum.reduce([np.where(z//10**11==25,z%10**11,10**12)for z in costs])
            return costs[0]%10**11
        cost=tab(0)+tab(1)
        result.append([c,d,len(cost),int(cost.min()),int((cost>=10**12).sum())])
    assert sum(v[2]for v in result)==212764
    return result
def seed_cases(u,v,W):
    out=[]
    for a,b,t in itertools.product([-1,1],repeat=3):
        x=u-a*46;y=v-b*46
        safe=(np.maximum(abs(3*x+t*y),abs(3*y-t*x))<=14)&((u+v)%2==0)
        assert int(safe.sum())==45
        out.append([a,b,t,int(W[safe].sum())])
    return out
def first():
    f=here.parent/'astra63_skeleton190'/'weights.json'
    src=json.loads(f.read_text());w=src[:630]
    w+=[sum(src[630+i:])for i in range(35)for _ in range(i+1)]
    x,y,W=pricegrid(w)
    T=exact_menu(W);seeds=seed_cases(x,y,W)
    old=min(v[3]for v in T);cap=int(W.sum())
    sam=seeds[0][-1];assert all(k[-1]==sam for k in seeds)
    slack=cap-sam-189*old
    nm=int((W>slack).sum())
    assert old==10000003 and cap==1898044843 and sam==7547272 and slack==497004
    return dict(pinned=sha(f),total=cap,minimum=old,seed=sam,slack=slack,mandatory=nm)


from fractions import Fraction as F
import math
import numpy as np
def cells():
 # θ=2 atan(t). U=(1-t²)x+2ty, with positive denominator 1+t²
 z=10**14
 roots={}
 def put(k,x,y):
    if k in roots:assert roots[k]==(x,y)
    roots[k]=x,y
 def Q(r):put(('r',r),r,r)
 def solve(a,b,c):
    if a<0:a,b,c=-a,-b,-c
    if a==0:
        if b:Q(F(-c,b))
        return
    g=math.gcd(math.gcd(a,b),c)
    a//=g;b//=g;c//=g
    D=b*b-4*a*c
    if D<0:return
    q=math.isqrt(D)
    if q*q==D:
        Q(F(-b+q,2*a));Q(F(-b-q,2*a));return
    s=math.isqrt(D*z*z)
    for k in (-1,1):
        m=-b*z+k*s
        put(('a',a,b,c,k),F(min(m,m+k),2*a*z),F(max(m,m+k),2*a*z))
 Q(F(0))
 solve(1,2,-1)
 pts=[(x,y)for x in range(-14,15)for y in range(-14,15)if (x+y)%2==0 and x*x+y*y<=200]
 for x,y in pts:
    for m in [0,10]:solve(-x-m,2*y,x-m)
 sep=sorted(roots.values())
 assert all(x[1]<y[0]for x,y in zip(sep,sep[1:]))
 inds=[k for k,t in enumerate(sep)if t[0]==0 or t==roots['a',1,2,-1,1]]
 assert len(inds)==2
 vals=[]
 for k in range(*inds):
    l,r=sep[k][1],sep[k+1][0]
    t=((l+r)/2).limit_denominator(10000)
    assert l<t<r
    vals.append((t.numerator,t.denominator))
 assert sep[inds[0]+26]==(F(1,5),F(1,5))
 return pts,vals

def patterns():
 L,values=cells()
 by=[]
 for p,q in values:
    here=set()
    a=q*q-p*p;b=2*p*q;z=10*(p*p+q*q)
    U=lambda x,y:a*x+b*y
    V=lambda x,y:a*y-b*x
    K=[(x,y)for x,y in L if 0<U(x,y)<z]
    for i,j in K:
        if -z<V(i,j)<0:
            s=tuple((x,y)for x,y in K if 0<V(x-i,y-j)<z)
            assert len(s)>=30
            here.add(s)
    by.append(sorted(here))
 return by


def unrestricted(u,v,W):
    # A translated terminal mask cannot occupy any marker outside the box;
    # candidate anchors themselves, on the other hand, may lie outside.
    by=patterns()
    assert len(by)==56
    PP=sorted(set(t for g in by for t in g))
    minima={};outside=[];count=0;best=None
    full=int(W.sum())
    threshold=(full-186*10**9)//4
    price=np.where((u+v)%2==0,W,10**10)
    for k,S in enumerate(PP):
        x,y=zip(*S)
        x0=min(x);y0=min(y);r=139-max(x)+x0;s=139-max(y)+y0
        T=np.zeros((r,s),dtype=np.int64)
        for i,j in S:
            T+=price[i-x0:i-x0+r,j-y0:j-y0+s]
        # An admissible translation preserves parity of both indices.
        active=(np.arange(r)[:,None]-x0+np.arange(s)[None,:]-y0)%2==0
        count+=int(active.sum())
        assert np.all(T[~active]>10**10)
        low=int(T.min())
        assert low<10**10
        minima[S]=low
        if best is None or best[0]>low:
            I,J=np.unravel_index(T.argmin(),T.shape)
            best=[low,k,int(I-x0-69),int(J-y0-69)]
        ii,jj=np.where(T<=threshold)
        outside.extend(int(a)for a in np.maximum.reduce((ii+max(x)-x0-69,69-ii,jj+max(y)-y0-69,69-jj)))
    steps=[min(minima[s]for s in g)for g in by]
    assert len(PP)==1224 and count==9986160
    return dict(angle_cells=len(by),masks=len(PP),translated=count,best=best,angle_floors=steps,
                cheap=threshold,cheap_masks=len(outside),min_maxnorm=min(outside))
def price(name,calib=False):
    f=here/(name+'.json');w=json.loads(f.read_text())
    u,v,W=pricegrid(w)
    T=exact_menu(W)
    seeds=seed_cases(u,v,W)
    B=int(W.sum())
    assert min(y[3]for y in T)>=10**9
    full=unrestricted(u,v,W)
    R=full['best'][0]
    deficit=190*10**9-B
    escapes=(deficit+(10**9-R)-1)//(10**9-R)
    if name=='seed':
        assert min(s[3]for s in seeds)>=10**9
        assert B<187*10**9+3*R and escapes==4
        assert min(full['angle_floors'][26:])>full['cheap'] and full['min_maxnorm']==51
        assert sm((pt('1.4')/pt('3.16227')+pt('.02')*pt('1.414214'))*pt('1.055'),'.5')
        assert sm(pt('3.16227')*pt('3.16227'),10) and big(pt('1.414214')*pt('1.414214'),2)
        assert sm(pt('13.992')/pt('.9995'),14)
        assert sm(2*H(pt('.0005'))*pt('.9995'),1)
        assert sm(pt('4.617')/pt('.9995'),'4.62')
    return dict(price_digest=sha(f),total=B,base=T,seeds=seeds,free=full,exceptions_needed=escapes,
                three_carrier_shortfall=187*10**9+3*R-B)
if __name__=='__main__':
    check=first()
    assert check['mandatory']==1264
    info=dict(calibration=controls(),original=check,
              prices={name:price(name)for name in ['cost','refined','seed']},price_scale=10**9,
              pins=pins,interval_scale=K)
    f=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    f.write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
    print(sha(f))
    for k,t in info['prices'].items():print(k,t['total'],t['free']['best'],t['exceptions_needed'])
