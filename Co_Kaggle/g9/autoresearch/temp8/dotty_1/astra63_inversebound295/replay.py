"""n295: inverse gap and simultaneous strip intersection replay. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):return hashlib.sha256((Path("submissions")/f if f=="submission_13.csv" else Path(f)).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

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




from geometry295 import M,W,Z,P,R,C,B,breaks,L,D,K as SLOTS,core,holes,UV,V,dual
from itertools import product
from decimal import Decimal as Dec,localcontext
from collections import Counter
with open('submissions/submission_13.csv')as f:
    source=[t for t in csv.DictReader(f)if t['n']=='294']
assert [int(r['square_id'])for r in source]==list(range(294))
base=[tuple(q[k]for k in ('x','y','angle'))for q in source]
p=[tuple(map(rat,t))for t in base]
def inscribed():
    ax=pt('.0002');dd=pt('.004')
    assert sm(2*H(ax)*Z,M)
    # The donor angular windows and rounding of centers in L1.
    root=pt('1.414214');assert big(root*root,2)
    assert sm(2*H(dd)*root*(R+60001),M)
    # Any point of the next nominal oblique ring violates a wall.
    assert big(25/(2*root)*M-30000+M//2,W//2)
    labels={}
    for i,(x,y,a) in enumerate(p):
        if i<174:assert sm(abs(a),'1e-12');continue
        u,v=7-(i-174)%15,2*((i-174)//15)-7
        slot=UV.index((u,v))
        X,Y=D[slot]
        assert sm(abs(x*M-X)+abs(y*M-Y),'1.01')
        assert sm(abs(a-pi2/2),'1e-12')
        assert slot not in labels
        labels[slot]=i
    assert set(labels)==core
    return labels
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
def changed(labels):
    with localcontext()as ctx:
        ctx.prec=50
        held=[];paid=[];mapping={i:k for k,i in labels.items()}
        for i,(x,y,a)in enumerate(base):
            x=Dec(x)*Dec('1.00030')
            y=Dec(y)*Dec('1.00030')
            a=Dec(a)+Dec('.00010')*(-1)**i
            pay=i in {labels[t]for t in holes}
            if pay:
                x+=Dec('.000014')*(-1)**i
                y+=Dec('.000012')*(-1)**(i//2)
            X,Y,T=rat(x),rat(y),rat(a)
            if i<174:assert sm(abs(T),'.0002')
            else:
                x0,y0=D[mapping[i]]
                assert sm(abs(T-pi2/2),'.004')
                assert sm(abs(X*M-x0),29999)and sm(abs(Y*M-y0),29999)
            (paid if pay else held).append((str(x),str(y),str(a)))
    assert len(held)==290 and len(paid)==4
    return physical(held+paid,'17.693042929357346')
# Seventeen independent open stripes cover every inscribed z-square.
def levels(phase):
    out=[j*P+phase for j in range(-8,9)]
    assert W//2+out[0]<Z and W//2-out[-1]<Z and P<Z
    return out
def gapbound(slots,k,phase):
    g=[];pooled=[]
    for p in levels(phase):
        cuts=[]
        for d in slots:
            a,b=D[d][::(-1 if k else 1)]
            r=R-abs(p-a)
            if r>0:cuts.append((b-r,b+r))
        cuts.sort()
        vals=[q[0]-t[1] for t,q in zip([(0,-W//2)]+cuts,cuts+[(W//2,0)])]
        assert min(vals)>=0
        g.append(sum(v//Z for v in vals))
        pooled.append(sum(vals)//Z)
    return sum(g),sum(pooled),g
def holes_bound(labels):
    out=[];sub=sorted(holes)
    for mask in range(16):
        omit={d for i,d in enumerate(sub)if mask>>i&1}
        stats=[gapbound(core-omit,k,a)for k in [0,1]for a in [-1510000,1510000,-500000,500000,0]]
        cap=min(t[0]for t in stats);need=174+len(omit)
        if not mask:assert cap==need
        else:assert cap<need
        out.append(dict(omit=sorted(labels[t] for t in omit),mincap=cap,need=need,pooled_min=min(t[1]for t in stats),
                        charges=[t[:2]for t in stats],witness=min(stats)))
    return out
def phases():
    a,b=1510000,1310000
    return [(a,-a),(a,b),(b,a),(-a,a),(-a,-b),(-b,-a)]
def saturated():
    evidence=[]
    for p,q in phases():
        marks=[(x,y)for x in levels(p)for y in levels(q)]
        spent=[(j,d)for j,(x,y)in enumerate(marks)for d in core if abs(D[d][0]-x)+abs(D[d][1]-y)<R]
        assert len(spent)==len({j for j,d in spent})==115
        evidence.append((p,q,len(spent),hashlib.sha256(str(sorted(spent)).encode()).hexdigest()))
    return evidence
# Cover the entire admissible center square by open disks of radius 1/2
# around saturated marker points. Interior/edge/corner index types suffice.
def cover():
    rem=(W-M)//2-8*P;assert 0<rem<P//2
    def domain(k):
        return (-rem if k==-1 else -P//2,rem if k==1 else P//2)
    def neighbors(k):return ([-1,0] if k==1 else ([0,1] if k==-1 else [-1,0,1]))
    def disc(x,y):return [(i*P+a,j*P+b) for i in neighbors(x)for j in neighbors(y)for a,b in phases()]
    def rec(A,B,T,n=0):
        x1,x2=A;y1,y2=B
        nearest=min(max((x-u)**2 for x in A)+max((y-v)**2 for y in B)for u,v in T)
        if nearest<(M//2)**2:return 1,n,nearest
        assert n<16
        x=(x1+x2)//2;y=(y1+y2)//2
        kids=[rec(a,b,T,n+1)for a in [(x1,x),(x,x2)]for b in [(y1,y),(y,y2)]]
        return sum(t[0]for t in kids),max(t[1]for t in kids),max(t[2]for t in kids)
    return [[x,y,*rec(domain(x),domain(y),disc(x,y))]for x in [-1,0,1]for y in [-1,0,1]]
if __name__=='__main__':
    labels=inscribed()
    path=here/'dual.json'
    stats=dual(json.loads(path.read_text()))
    gaps=holes_bound(labels)
    hits=saturated()
    disks=cover()
    pos=physical(base,'17.656855')
    restored=changed(labels)
    result=dict(pins=pins,digest=sha(path),slots=stats,gaps=gaps,hits=hits,disks=disks,
                source=pos,restored=restored,interval_scale=K,grid_scale=M)
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(sha(out))
