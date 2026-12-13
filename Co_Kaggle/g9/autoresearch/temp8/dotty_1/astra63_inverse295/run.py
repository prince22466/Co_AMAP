"""294 to 295: inverse gap release. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=17.693042929357346
L=17.656854249492397
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (294,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(294)
C=17.693036
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
r=q-[L/2,L/2,0]
ii=np.arange(len(q))
T=ii[np.abs(q[:,2])>.01]
A=ii[np.abs(q[:,2])<.01]
R=np.array([[1,1],[1,-1]])*np.sqrt(.5)
UV=r[T,:2]@R
# Exact x+y*sqrt(2) with common denominator K. No floating point
# in breakpoint comparisons, capacity accounting or finite DP.
from math import isqrt
from typing import NamedTuple
K=1_000_000
U=range(-7,8)
J=range(-8,9)
class Surd(NamedTuple):
    x:int
    y:int=0
    def __neg__(a):return Surd(-a.x,-a.y)
    def __add__(a,b):return Surd(a.x+b.x,a.y+b.y)
    def __sub__(a,b):return a+(-b)
    def times(a):return Surd(2*a.y,a.x)
    def units(a):
        return a.x+(isqrt(2*a.y*a.y)if a.y>=0 else -1-isqrt(2*a.y*a.y))
    def floor(a):return a.units()//K
    def __lt__(a,b):return (a-b).units()<0
    def __le__(a,b):return (a==b)or(a<b)
    def __gt__(a,b):return b<a
    def __ge__(a,b):return b<=a
    def __float__(a):return float((a.x+a.y*np.sqrt(2))/K)
def Q(i):return Surd(K*i)
half=Surd(K//2)
def first(t,i):return Q(t).times()-Q(i)-half
def scope(t):return [i for i in U if Q(2)<first(t,i)<Q(5)]
def full(t):return [i for i in U if -Q(3)<first(t,i)<Q(2)]
def low(i,t):return (Q(i)-half).times()-Q(t)
def high(i,t):return (Q(i)+half).times()-Q(t)
def breaks(i,B):
    # All thresholds along the positive side and the reflected
    # transpose: moving a single positive extent up until the next event.
    w={Q(3),Q(4),Q(5)}
    for j in (i,-i):
        for t in J:
            V=scope(t)
            if j not in V:continue
            f=first(t,j);w|={f,f+Q(1)}
            for p in [-B]+[high(k,t)for k in V if k<j]:
                for m in range(18):
                    z=(Q(t)-p-Q(m)).times()
                    assert z.x%2==0 and z.y%2==0
                    w.add(Surd(z.x//2,z.y//2))
    return sorted(x for x in w if Q(3)<=x<=Q(5))
def states(i,B,frac):
    bs=breaks(i,B)
    if frac:return [(x,x,2*x.units())for x in bs]
    return [(x,Q(k)-x,2*k)for x in bs for k in range(6,11)if Q(3)<=Q(k)-x<=Q(5)]
def part(t,B,active):
    # active: list of (U, list of possible positive extents) in increasing
    # U. Store last active column index; each right endpoint is fixed.
    m=len(active)
    end=low(full(t)[0],t) if full(t) else B
    last=[-B];p=0;ans=0
    for j,(i,d)in enumerate(active):
        lo=[max(low(i,t),Q(t)-z.times())for z in d]
        add=np.array([[(l0-w).floor()for l0 in lo]for w in last],dtype=int)
        yes=np.array([first(t,i)<z for z in d])
        yes=yes.reshape((1,)*j+(-1,))
        inds=np.arange(len(d)).reshape(yes.shape)
        ans=np.expand_dims(ans,-1)+np.where(yes,add[np.expand_dims(p,-1),inds],0)
        p=np.where(yes,j+1,np.expand_dims(p,-1))
        last.append(high(i,t))
    assert np.min(ans)>=0 and min((end-v).floor()for v in last)>=0
    return ans+np.array([(end-z).floor()for z in last])[p]
def tabulate(B,frac=False):
    # F = 2*oblique + sum of horizontal and vertical gap floors.
    # In the fractional relaxation positive and negative ends decouple
    # as two identical systems. Solve one copy and divide by K.
    ss={i:states(i,B,frac)for i in U}
    assert [i for i in U if any(not Q(3)<=z[0]<=Q(5)for z in ss[i])]==[]
    groups={i:[] for i in U}
    for t in J:
        s=scope(t)
        if not full(t):assert not s or not scope(-t)
        if not s:continue
        assert s==list(range(s[0],s[-1]+1))and len(s)<=3
        base=int(part(t,B,[(i,[Q(4)])for i in s]).item())
        for sign in [-1,1]:
            for face in range(1 if frac else 2):
                v=[(i,[a[face]for a in ss[sign*i]])for i in s]
                part0=part(t,B,v)-base
                if sign<0:part0=part0.T
                groups[max(sign*i for i in s)].append(part0)
    hist=[];tape=[]
    opt=np.array(0,dtype=np.int64)
    for i in U:
        tab=np.expand_dims(opt,-1)+np.array([a[2]for a in ss[i]],np.int64)
        for g in groups[i]:tab+=g*(K if frac else 1)
        if tab.ndim==3:
            tape.append(tab.argmax(0))
            opt=tab.max(0)
        else:opt=tab
        hist.append(dict(i=i,states=len(ss[i]),transitions=int(tab.size),maximum=int(opt.max())))
    idx=list(map(int,np.unravel_index(opt.argmax(),opt.shape)))
    for k in tape[::-1]:idx.insert(0,int(k[idx[0],idx[1]]))
    profile=[ss[i][j] for i,j in zip(U,idx)]
    value=int(opt.max())+(174*K if frac else 348)
    return dict(B=B,hist=hist,best=profile,value=value)
def direct(profile,B,offset=Q(0)):
    # Independent angular chord count from actual re-registered
    # tilted rectangles; no DP accumulation or side partition used.
    result=[]
    for axis in (0,1):
        per=[]
        for t in J:
            x=Q(t)+offset
            last=-B;score=0
            for i,(p,m,num)in zip(U,profile):
                if axis:p,m=m,p
                y0=max((Q(i)-half).times()-x,x-p.times())
                y1=min((Q(i)+half).times()-x,x+m.times())
                if y0<y1:
                    assert last<=y0 and y1<=B
                    score+=(y0-last).floor()
                    last=y1
            per.append(score+(B-last).floor())
        result.append(per)
    return result
def receipt(P,B):
    ntilt=sum(q[2]for q in P)//2
    acc=direct(P,B)
    cost=2*ntilt+sum(map(sum,acc))
    return dict(paid=ntilt,central=acc,totals=list(map(sum,acc)),score=cost,
                offcenter={str(d):list(map(sum,direct(P,B,Surd(d))))for d in (-145000,145000)})
def treatment():
 B=Surd(8846518)
 info=tabulate(B)
 p=info['best'];ctrl=p[:1]+p[-2:-1]+p[1:-2]+p[-1:]
 return p,ctrl
def phase_scan(P,B):
    from itertools import combinations
    r=Q(9)-B
    w={(0,-B),(0,B)}
    for i,(p,m,num)in zip(U,P):
        w|={(-1,(Q(i)-half).times()),(-1,(Q(i)+half).times())}
        for z in [p,m]:
            w|={(1,-z.times()),(1,z.times())}
    def mid(x):
        assert x.x%2==0 and x.y%2==0
        return Surd(x.x//2,x.y//2)
    cut={Q(0)}
    for (a,o),(b,h) in combinations(w,2):
        if a==b:continue
        pos=o-h if a<b else h-o
        v=pos.floor()
        for u in [v,v+1]:
            x=pos-Q(u)
            if abs(a-b)==2:x=mid(x)
            if -r<x<r:cut.add(x)
    lines=sorted(cut|{-r,r})
    allp=sorted(cut|{mid(v+w)for v,w in zip(lines,lines[1:])})
    capacities=np.array([direct(P,B,t)for t in allp])
    delta=capacities-np.array([17,15,13,11,9,7,6,6,6,6,6,7,9,11,13,15,17])
    return dict(n=len(allp),maximum_absolute_change=int(abs(delta).max()),minimum=capacities.sum(2).min(0).tolist(),
                maximum=capacities.sum(2).max(0).tolist(),
                minimum_opened=(delta>0).sum(2).min(0).tolist(),
                low=[allp[k]for k in capacities.sum(2).argmin(0)])
B=C/2
def pack(profile):
   uv=np.array([(i,float(p)-j-.5) for i,(p,m,num)in zip(U,profile) for j in range(num//2)])
   return np.c_[uv@R,np.full(len(uv),np.pi/4)]
def corners():
 P=[];ids=[]
 for kx,ky,e in [(1,-1,12),(-1,1,12),(1,1,7),(-1,-1,7)]:
    for s in range(e+1):
       for i in range(s+1):
         P.append([(B-.5-i)*kx,(B-.5-s+i)*ky,0]);ids.append([kx,ky,s,i])
 return np.array(P),np.array(ids)
def rebuild(profile):
    Q=pack(profile)
    P,ids=corners()
    assert len(P)==254
    moved=~(sat(P,Q).min(1)>-1e-8)
    clean=np.flatnonzero(~moved)
    conflict=sat(P,P)<-1e-8
    np.fill_diagonal(conflict,False)
    left=[i for i in clean if ids[i,0]!=ids[i,1]]
    right=[i for i in clean if ids[i,0]==ids[i,1]]
    assert not conflict[np.ix_(left,left)].any()and not conflict[np.ix_(right,right)].any()
    # Deterministic maximum matching and alternating-path cover.
    neigh={i:[j for j in right if conflict[i,j]]for i in left}
    mate={}
    def augment(i,seen):
        for j in neigh[i]:
            if j in seen:continue
            seen.add(j)
            if j not in mate or augment(mate[j],seen):mate[j]=i;return True
        return False
    for i in left:augment(i,set())
    Lset=set(left)-set(mate.values())
    Rset=set()
    todo=sorted(Lset)
    for i in todo:
        for j in neigh[i]:
            Rset.add(j)
            if mate[j]not in Lset:
                todo.append(mate[j]);Lset.add(mate[j])
    selected=sorted(Lset|(set(right)-Rset))
    assert len(set(mate.values()))==len(mate)
    assert all(conflict[i,j] for j,i in mate.items())
    assert len(selected)+len(mate)==len(clean) and not conflict[np.ix_(selected,selected)].any()
    X=np.vstack([Q,P[selected]])
    log=dict(total=len(X),charged=len(Q),axial=len(selected),prospects=len(clean),rejected=len(clean)-len(selected),matching=[(int(i),int(j))for j,i in mate.items()],
             sectors={str((sx,sy)):int(np.sum((ids[selected,0]==sx)&(ids[selected,1]==sy)))for sx,sy in [(1,-1),(-1,1),(1,1),(-1,-1)]})
    return X,log
def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent
def run():
    assert len(T)==120 and len(A)==174 and abs(verts(q).max()-L)<1.e-10
    assert np.max(abs(abs(q[T,2])-np.pi/4))<1.e-10
    base=[(Q(4),Q(4),16)]*15
    initial=set((i,j+.5)for i in U for j in range(-4,4))
    assert set(map(tuple,UV.round(9)))==initial
    sig=[17,15,13,11,9,7,6,6,6,6,6,7,9,11,13,15,17]
    cert={}
    for b in (8846518,8849240,8849250):
        BB=Surd(b)
        assert direct(base,BB)==[sig,sig]
        z=tabulate(BB)
        rec=receipt(z['best'],BB)
        assert rec['score']==z['value']==(590 if b==8849250 else 588)
        f=tabulate(BB,True)
        verify_frac=direct(f['best'],BB)
        assert verify_frac[0]==verify_frac[1] and f['value']==sum(verify_frac[0])*K+sum(x[2]for x in f['best'])
        cert[str(b)]=dict(integral=z,relaxed=f,direct=rec)
        print('half-width',b,'integer doubled',z['value'],'relaxed',f['value']/K)
    report=dict(pins=pins,source=audit(root/'source',q,L+8.e-6,L),proof=cert,
                targets=dict(payment_width=C,requested=W,incumbent=17.698042929357346))
    p,c=treatment()
    assert p==cert['8846518']['integral']['best'] and sorted(p)==sorted(c)
    for label,profile,total in [('intact',base,294),('inverse',p,280),('adjacent',c,281)]:
        Z,h=rebuild(profile)
        assert h['total']==total
        moved=set(map(tuple,(pack(profile)[:,:2]@R).round(9)))
        assert len(moved)==h['charged'] and len(moved&initial)==(120 if label=='intact' else 23)
        h.update(lines=receipt(profile,Surd(8846518)),scan=phase_scan(profile,Surd(8846518)),
                 off_donor=len(moved-initial),profile=profile,audit=audit(root/label,Z+[C/2,C/2,0]))
        if label=='intact':assert h['scan']['maximum_absolute_change']==0
        print(label,h['total'],h['lines']['totals'],h['scan']['minimum'],h['sectors'])
        report[label]=h
    f=root/'receipt.json'
    f.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

