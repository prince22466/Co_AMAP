"""n190: paired threshold pressure replay. Run from temp8."""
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


def rows(n):
    source=[r for r in csv.DictReader(open('submissions/submission_13.csv'))if int(r['n'])==n]
    assert [int(r['square_id'])for r in source]==list(range(n))
    return [tuple(t[k]for k in ('x','y','angle'))for t in source]

import math,itertools,collections
M=10000   # coordinate scale
RAYS=[(4,3,5),(12,5,13),(15,8,17),(24,7,25)]
def pts(data):
    q={}
    for i,j,t,p in data['weights']:
        assert all(isinstance(v,int)for v in [i,j,t,p])
        assert 0<=i<=6 and 0<=j<=6 and 0<=t<M and p>0
        x,y=i*M,j*M+t
        for a,b in [(x,y),(y,x)]:
            for u in (-a,a):
                for v in (-b,b):
                    assert q.setdefault((u,v),p)==p
    return q
def axial(P):
    # A translated unit interval through j: captures the suffix in the
    # preceding cell and the prefix of this one. Weight at j is separate.
    def rhs(i,j):
        lower={y%M:w for (x,y),w in P.items()if x==i*M and (j-1)*M<y<j*M}
        upper={y%M:w for (x,y),w in P.items()if x==i*M and j*M<y<(j+1)*M}
        a=b=sum(lower.values())
        for t in sorted(set(lower)|set(upper)):
            a+=upper.get(t,0)-lower.get(t,0);b=min(b,a)
        return b
    idx=range(-6,7)
    return min(P.get((i*M,j*M),0)+rhs(i,j)+rhs(j,i)for i in idx for j in idx)
def less(a,b):
    # a < b sqrt(2)
    if a<0:return b>=0 or a*a>2*b*b
    return b>0 and a*a<2*b*b
def proof(case):
    D=case['scale'];assert D==10**9
    P=pts(case)
    eps=case['erosion']
    assert eps in [10,50]
    r=M//2-eps
    rays=RAYS[:case['types']]
    assert len(rays) in [1,4]
    assert all(c*c+s*s==d*d for c,s,d in rays)
    A=axial(P)
    assert A>=D,(A,D)
    buckets=collections.defaultdict(list)
    for (x,y),w in P.items():buckets[x//M,y//M].append((x,y,w))
    def near(i,j):
        for a,b in itertools.product(range(i-1,i+2),range(j-1,j+2)):
            yield from buckets[a,b]
    reports=[]
    for c,s,d in rays:
        lowest=100*D
        for i in range(32):
            for j in range(i+1):
                X,Y=i*2000,j*2000
                pts0=[(x-X,y-Y,w)for x,y,w in near(i//5,j//5)]
                for v in [-s,s]:
                    low=sum(w for x,y,w in pts0 if abs(c*x+v*y)<r*d and abs(c*y-v*x)<r*d)
                    lowest=min(lowest,low)
        assert lowest>=D,(lowest,c,s)
        reports.append([c,s,d,lowest])
    # Diamond slots: optional, at most one unit per site.
    short={}
    for m in range(-8,9):
        for n in range(-8,9):
            if (m+n)%2:continue
            u=M*((m+n)//2);v=M*((m-n)//2)
            total=sum(w for (x,y),w in P.items()
                if less(x+y,u+r) and less(-x-y,r-u) and less(x-y,v+r) and less(y-x,r-v))
            short[m,n]=max(0,D-total)
    assert len(short)==145
    cap=sum(P.values())+sum(short.values())
    assert cap<190*D,(cap,eps)
    return dict(erosion=eps,marker_count=len(P),axial=A,rational=reports,diamond_slack=sum(short.values()),
            sites_below_full=sum(x>0 for x in short.values()),max_single_short=max(short.values()),marker_budget=sum(P.values()),ceiling=cap//D,unrounded=cap)


def calibrate(n,P):
    # This branch prices arbitrary non-register bearing boxes. Centers may move
    # ±.00004, bearings ±.0002 about the record. Uprights remain completely free.
    source=rows(n);active=[j for j,t in enumerate(source)if F(t[2])]
    assert n-len(active)==(114 if n==182 else 110)
    assert sm((pt('.4998')+pt('.00004')*pt('1.414214'))*pt('1.0002'),'.5')
    def live(x,y,a):
        c,s=cs(a);b=pt('.4998');p=0
        for (u,v),w in P.items():
            dx=u*K//M;dy=v*K//M
            if abs(dx-x.l)>K or abs(dy-y.l)>K:continue
            X,Y=I(dx)-x,I(dy)-y
            if sm(abs(X*c+Y*s),b) and sm(abs(Y*c-X*s),b):p+=w
        return p
    st=[]
    for shifted in (False,True):
        sign=[];w0=w1=10**9*(n-len(active))
        from collections import Counter
        paired=[]
        for i in active:
            t=source[i]
            same=[j for j in active if source[j][2]==t[2]]
            k=same[(same.index(i)+shifted)%len(same)]
            paired.append((t[0],source[k][1],t[2]))
            x,y,a=map(rat,paired[-1])
            v=live(x,y,a);u=live(x,y,-a)
            if u>v:sign.append(i)
            w0+=v;w1+=max(v,u)
        for k in [0,1]:
            assert Counter((source[j][k],source[j][2])for j in active)==Counter((t[k],t[2])for t in paired)
        assert w0<=sum(P.values())<w1,(n,shifted,w0,w1)
        st.append(dict(shifted=shifted,flips=sign,held_sign_charge=w0,chosen_sign_charge=w1,
                       overlap_budget_excess=w1-sum(P.values())))
    return dict(n=n,free_uprights=n-len(active),actual=physical(source,'13.992'if n==182 else '14'),phase_tests=st)

def envelope(e):
    # All markers may be scaled inward by sigma; this extra movement is
    # allowed only in the smaller-width extension to near-uprights.
    shift=[('.00045','.00065'),('.0002','.0002')]if e==10 else[('.002','.004'),('.0015','.004')]
    for j,(d,a)in enumerate(shift):
        contraction=pt('.00004')if j else pt(0)
        q=(pt('.5')-pt(e)/M+pt('1.414214')*(pt(d)+7*contraction))*(1+pt(a))
        assert sm(q,'.5')
        assert sm(pt(2),pt('1.414214')*pt('1.414214'))
        if j:assert sm(2*H(pt('.00004'))*(1-contraction),1)and sm(pt('13.992')/(1-contraction),14)
    # Minimum projected half-width .62, reduced by at most .004 by a
    # small independent spin. The next lattice rings cannot enter.
    assert all(100*(c+s)>=124*d for c,s,d in RAYS)
    assert big(pt('6.4')-pt('.002')+pt('.62')-pt('.004'),7)
    assert big(9/pt('1.414214')-pt('.002')+pt('.707')-pt('.004'),7)
    return shift
if __name__=='__main__':
    cost=here/'cost.json';data=json.loads(cost.read_text())
    assert [(t['types'],t['erosion'])for t in data]==[(1,10),(4,50),(4,10)]
    reports=[proof(t)for t in data]
    assert [r['ceiling']for r in reports]==[183,189,185]
    assert all(not r['diamond_slack']for r in reports)
    budget=pts(data[0])
    positive=[calibrate(n,budget) for n in (182,183)]
    out=dict(proofs=reports,controls=positive,envelopes=[[e,*envelope(e)]for e in [10,50]],
             scale=10**9,interval_scale=K,pins=pins,digest=sha(cost))
    target=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    target.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    print(sha(target));print(reports)
