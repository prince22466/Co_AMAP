"""n242: charged opposite rows and a false two-grain join. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(p):
    p=str(p)
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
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

import math,collections,resource,time,itertools




from bisect import bisect_left,bisect_right
def markers(mode,q):
    h=21 if mode<2 else 20
    # Unit of distance in the nominal grid before any contraction.
    E=F(1,80) if mode<2 else F(3,1000)
    rho=F(1,2)-E
    dr,ang=(F(7,1000),F(5,1000)) if mode<2 else (F(1,1000),F(18,10000))
    # Axis extension at W<=15.995; use sigma=1 at W<16 with axial exact.
    sigma=F('0.99996')
    assert (1+F('0.00004'))*sigma<1 and 16*sigma>F('15.995')
    assert (rho+F(17,13)*(dr+8*(1-sigma)))*(1+ang)<F(1,2)
    assert dr+ang < F(3,2)*E
    w={(i,j):v for i,j,v in q}
    assert len(w)==len(q) and all(v>0 and max(abs(i),abs(j))<8*h and (i%h==0 or j%h==0)for i,j,v in q)
    # Exact threshold sweeps for any axial center.
    def tail(i,j,rev):
        def price(t):return w.get((t,i*h)if rev else (i*h,t),0)
        return min(
            sum(price(t+(j if t<=u else j-1)*h)for t in range(1,h))for u in range(h))
    axial=min(w.get((i*h,j*h),0)+tail(i,j,False)+tail(j,i,True)for i in range(-7,8)for j in range(-7,8))
    # Nonnegative price sum on each entire occupied slot, even under
    # independent translations, angles and longitudinal dislocations.
    families=[]
    for typ,(C,S,H0) in enumerate([(24,7,25),(12,5,13)]):
      c=F(C,H0);s=F(S,H0)
      d=1/(2*c);D=c+s-s/(2*c*c)
      kappa=c*c-s*s;t=((F('7.997495')-(c+s)+s/(4*c*c))/c)%1
      amps=[-t/kappa,0,t]
      continuous=(mode>=2 or (mode==1 and typ==0))
      if typ==1 and mode==2:amps=amps[:2]
      if typ==1 and mode==3:amps=amps[1:]
      assert max(map(abs,amps))<F('.53') and c*c+s*s==1 and c+s<=F(17,13)
      assert (8+D/2)/c+F('.53')<11 and (c+s)*8+s*D/2+F(1,4)<12
      unit=h*H0
      for sign in (-1,1):
        # f coordinate v fixed within a rank. e-coordinate u free on
        # a closed interval when this hand uses continuous amplitudes.
        projections=[(C*x-sign*S*y,sign*S*x+C*y,w0)for x,y,w0 in q]
        window=rho*unit
        cost=10**30;counts=segments=0
        for k in range(-12,13):
            v=s*D/2+F(sign,4)+k
            hmax=8-(c+s)/2+F(3,2)*E
            # x=c*u+sign*s*v; y=c*v-sign*s*u
            xx=[(a*hmax-sign*s*v)/c for a in [-1,1]]
            yy=[(c*v+a*hmax)/(sign*s)for a in [-1,1]]
            lo=max(min(xx),min(yy));hi=min(max(xx),max(yy))
            if lo>hi:continue
            u0=sign*(c*D/2-s*k/c)-s*d/2
            steps=[amp*kappa**(2*max(0,2-k))*(1 if sign==1 else kappa)for amp in amps]
            # Integer open guard on all projections. Units here are h*H0.
            t1=math.floor(unit*(v-rho));t2=math.ceil(unit*(v+rho))
            charges=sorted((u,w0)for u,f,w0 in projections if t1<f<t2)
            X=[u for u,_ in charges]
            prefix=[0]+list(itertools.accumulate(w0 for _,w0 in charges))
            def evaluate(u):
                nonlocal cost,counts
                first=bisect_right(X,math.floor(u-window))
                last=bisect_left(X,math.ceil(u+window))
                cost=min(cost,prefix[last]-prefix[first]);counts+=1
            for j in range(-11,12):
                U=u0+sign*j
                if continuous:
                    a=max(lo,U+min(steps));b=min(hi,U+max(steps))
                    if a>b:continue
                    a*=unit;b*=unit
                    segments+=1;evaluate(a)
                    L=bisect_left(X,math.ceil(a-window));R=bisect_right(X,math.floor(b-window))
                    for x in X[L:R]:evaluate(x+window)
                else:
                    for du in steps:
                        if lo<=U+du<=hi:
                            segments+=1;evaluate((U+du)*unit)
        families.append(dict(slope=[-sign*S,C],ranges=segments,events=counts,minimum=cost))
    total=sum(w.values())
    floor=min([axial]+[f['minimum']for f in families])
    assert total<242*floor,(mode,total,axial,families,total/floor)
    return dict(mode=mode,tilts=families,axial_min= axial,price=total,grain_floor=floor,cap=total//floor,remainder=242*floor-total)
Q=json.loads((here/'prices.json').read_text())
sheets=[markers(i,q)for i,q in enumerate(Q)]

def brace(hand):
    c,s=F(24,25),F(7,25)
    d=1/(2*c);D=c+s-s/(2*c*c)
    # exact hand, longitudinal column j, transverse row k
    ans=[]
    for j in range(-2,6):
        for k in range(-11,12):
            x=hand*(D/2+c*j);y=hand*d/2-j*s+k/c
            if max(abs(x),abs(y))+(c+s)/2<=C/2:ans.append((x,y,hand,j,k))
    return ans
def cost(p,q):
    # opposite bearings +atan(7/24), -atan(7/24)
    assert p[2]==-q[2] and p[2]!=0
    x=abs(p[0]-q[0]);y=abs(p[1]-q[1])
    return max(24*x+7*y,7*x+24*y)/25-F('1.1904')
def columns(l,r):
    return [(s*(C/2-F(1,2)-j),F(k),0,j,k) for s,m in [(-1,l),(1,r)] for j in range(m) for k in range(-7,8)]
def poses(A):
    return [(repr(float(x*F('1.0000002'))),repr(float(y*F('1.0000002'))),repr(-h*math.atan2(7,24)))for x,y,h,j,k in A]
C=F('15.994990')
L=brace(-1);R=brace(1)
assert (len(L),len(R))==(114,113)
def matching(edges):
    nbr=[[]for _ in L]
    for i,j in edges:nbr[i].append(j)
    link={}
    def augment(i,seen):
        for j in nbr[i]:
            if j in seen:continue
            seen.add(j)
            if j not in link or augment(link[j],seen):
                link[j]=i;return True
        return False
    for i in range(len(L)):augment(i,set())
    match=sorted((i,j)for j,i in link.items())
    assert len(set(i for i,j in match))==len(match)
    # Alternating-reach cover. Directly assert matching and disjoint complement.
    a=set(range(len(L)))-set(link.values())
    while True:
        b={j for i in a for j in nbr[i]}
        q=a|{link[j]for j in b}
        if q==a:break
        a=q
    coverL=sorted(set(range(len(L)))-a);coverR=sorted(b)
    assert len(coverL)+len(coverR)==len(match)
    assert all(i in coverL or j in coverR for i,j in edges)
    return match,coverL,coverR
allg={(i,j):cost(p,q)for i,p in enumerate(L)for j,q in enumerate(R)}
edges=[ij for ij,g in allg.items()if g<0]
pairs,a,b=matching(edges)
severe=[ij for ij,g in allg.items()if g<F('-.04')]
robust,_,_=matching(severe)
assert len(pairs)==len(robust)==57
# error bound per projected SAT inequality under ±.007 each coordinate
# and ±.005 rad each angle, relative to exact opposite orientations.
assert all(max(abs(L[i][k]-R[j][k])for k in (0,1))<F('1.25')for i,j in robust)
assert F('.014')*F('1.415')+F('.005')*F('1.415')*F('1.25')+F('.005')*F('1.415')<F('.04')
u=[p for i,p in enumerate(L)if i not in a];v=[p for j,p in enumerate(R)if j not in b]
assert len(u)+len(v)==170
paid=dict()
def control(A):
    return physical(poses(A),'15.995')
paid['left']=control(L+columns(2,6))
paid['right']=control(R+columns(6,2))
paid['joint']=control(u+v+columns(2,2))
assert len(L)+len(R)+len(columns(1,0))==242

def paid_marks(A,mode):
    # Independent check on the actual rounded pose rows, not their stamps.
    grid=21 if mode<2 else 20
    scale=F('.99996')/grid
    tiles=collections.defaultdict(list)
    for k,(i,j,w)in enumerate(Q[mode]):
        x=i*scale;y=j*scale
        tiles[math.floor(x),math.floor(y)].append((k,w,rat(x),rat(y)))
    owners=collections.Counter();costs=[]
    for raw in poses(A):
        x,y,a=map(rat,raw)
        c,s=cs(a);t=0
        for i,j in itertools.product(range(x.l//K-1,x.h//K+2),range(y.l//K-1,y.h//K+2)):
            for idx,w,X,Y in tiles[i,j]:
                dx=X-x;dy=Y-y
                if max(abs(dx).l,abs(dy).l)>K*3//4:continue
                if max(abs(c*dx+s*dy).h,abs(c*dy-s*dx).h)<K//2:
                    owners[idx]+=1;t+=w
        costs.append(t)
    return dict(cost=sum(costs),minimum=min(costs),shared=sum(v>1 for v in owners.values()),max_claim=max(owners.values()))
for name,A in zip(['left','right','joint'],[L+columns(2,6),R+columns(6,2),u+v+columns(2,2)]):
    paid[name]['cost0']=paid_marks(A,0)
    assert paid[name]['cost0']['shared']==0 and paid[name]['cost0']['minimum']>=sheets[0]['grain_floor']
falsecost=paid_marks(L+R+columns(1,0),0)
assert falsecost['cost']>sheets[0]['price'] and falsecost['shared']>0
packet=dict(scale=K,seed='none; deterministic',pins=pins,prices_sha=sha(here/'prices.json'),certificates=sheets,
             controls=paid,join=dict(left=len(L),right=len(R),nominal=242,price0=falsecost,conflicts=len(edges),
             severe=len(severe),disjoint_robust=robust,remove_left=a,remove_right=b,keep_left=len(u),keep_right=len(v)))
dest=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
dest.write_text(json.dumps(packet,sort_keys=True,indent=2)+'\n')
print(sha(dest),[s['cap']for s in sheets],len(edges),len(robust),falsecost)
print('cpu',time.process_time(),'peak RSS KiB',resource.getrusage(0).ru_maxrss)

