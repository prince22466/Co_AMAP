"""n298: independent disjunctive return selector. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
import lzma
def payload(f):
    p=Path('submissions')/f if f=='submission_13.csv' else Path(f)
    return p.read_bytes() if p.exists() else lzma.decompress(p.with_suffix(p.suffix+'.xz').read_bytes())
def sha(f):return hashlib.sha256(payload(f)).hexdigest()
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

import math,collections,resource,time,itertools
from functools import lru_cache as memo
R=10**11
δ=pt('.12');r=pt('.0005');C=pt('17.7776')
g=['x','y','angle']
old=[tuple(row[k]for k in g)for row in csv.DictReader(open('submissions/submission_13.csv'))if row['n']=='299']
assert len(old)==299
Q=[(rat(x)-pt('8.89681849'),rat(y)-pt('8.89681849'),rat(t) if F(t)<F('.8') else rat(t)-pi2)for x,y,t in old]
assert all(sm(abs(t),'.5')for x,y,t in Q)
def digits(x):return int(x*10**12//K)
def norm(x,y):return abs(x)+abs(y)
def minext(t,spin):
    if big(t,pi2/2):t=pi2-t
    if not big(t,spin):return pt('.5')
    return H(t-spin)
@memo(None)
def options(i,j):
    x,y,a=Q[i];u,v,b=Q[j]
    h=pt('.5')+minext(abs(a-b),2*r)
    out={}
    for l,t in enumerate((a,b)):
        c,s=cs(t)
        for k,(g,h1) in enumerate(((c,s),(-s,c),(-c,-s),(s,-c))):
            rx,ry=u-x,v-y
            # Nominal inward half-plane, never ruling out equality.
            tgt=h-r*(abs(g*ry-h1*rx)+2*δ*norm(g,h1))-g*rx-h1*ry
            if not big(tgt,2*δ*norm(g,h1)):
                out[4*l+k]=g,h1,tgt
    assert out
    return out
def one(g,h,t,x,y):
    # Lower p.d on the displacement-difference box intersected by n.d>=t.
    trials=[pt(0),g*x+h*y]
    for a,b in [(x,g),(y,h)]:
        if big(abs(b),'.000001'):trials.append((a/b) if big(b,0)else (-a/-b))
    return max((z*t-2*δ*norm(x-z*g,y-z*h)).l for z in trials if z.l>=0)
@memo(None)
def row(i,j,X,Y,face=-1):
    assert 0<=i<=302 and 0<=j<299 and abs(X)<=R and abs(Y)<=R
    x,y=pt(X)/R,pt(Y)/R
    if i>=299:
        assert (X,Y)==[(-R,0),(R,0),(0,-R),(0,R)][i-299]
        u,v,t=Q[j]
        return (minext(abs(t),r)-C/2-x*u-y*v).l
    assert 0<=i<j
    alts=options(i,j)
    if face!=-1:alts={face:alts[face]}
    return min(one(*a,x,y)for a in alts.values())
def leaf(pair,d):
    ax=options(*pair)
    X,Y=d['face']
    k,=[k for k,(g,h,t)in ax.items()if sm(abs(g-pt(X)/R)+abs(h-pt(Y)/R),'.000000001')]
    U=set(pair);walls=collections.Counter();cash=0;net=[[0,0]for _ in range(299)]
    rail=[];angles=collections.Counter()
    for i,j,x,y,w in d['rows']:
        assert 0<w<=2*R
        f=k if (i,j)==pair else -1
        cash+=w*row(i,j,x,y,f)
        net[j][0]+=w*x;net[j][1]+=w*y
        U.add(j)
        if i<299:
            U.add(i);net[i][0]-=w*x;net[i][1]-=w*y
            angles[len(options(i,j))]+=1
            if w>1000000000:rail.append([i,j,w])
        else:walls[i]+=w
    max_motion=δ.h*sum(abs(x)+abs(y)for x,y in net)//R
    # Round upwards if needed (all factors divide here).
    assert max_motion*R==δ.h*sum(abs(x)+abs(y)for x,y in net)
    gap=cash-max_motion
    assert gap>0,(pair,k,gap)
    total=sum(w for *_,w in d['rows'])
    bound=digits(C.l+2*gap//sum(walls.values())) if walls else None
    return k,U,dict(case=k,face=d['face'],dual_margin_pm=digits(gap//total),
                    rows=len(d['rows']),walls=dict(walls),alternatives=dict(angles),roles=sorted(U),
                    width_floor_pm=bound,primary=rail)
def replay(D):
    # The unbranched convex relaxation has an integer feasible point.
    z=D['witness'];assert len(z)==598 and max(map(abs,z))*K<=δ.l*R
    def slack(i,j,x,y,f=-1):
        a,b=z[j*2:j*2+2]
        if i<299:
            a-=z[2*i];b-=z[2*i+1]
        return (x*a+y*b)*K//(R*R)-row(i,j,x,y,f)
    margins=[slack(*z)for z in D['rows']]
    assert min(margins)>0
    base={tuple(t)for t in D['rows']}
    packets=[];groups=[]
    for p in D['packets']:
        ij=tuple(p['pair'])
        branches=[leaf(ij,r)for r in p['branches']]
        assert {k for k,*_ in branches}==set(options(*ij))
        assert all(tuple(t[:4]) in base or tuple(t[:2])==ij for r in p['branches']for t in r['rows'])
        U=set.union(*(u for k,u,b in branches))
        groups.append(U)
        normals=options(*ij)
        faces=[]
        for k,u,b in branches:
            g,h,t=normals[k]
            # Necessary signed relative translation at the donor bearing.
            faces.append(dict(case=k,init_floor_pm=digits(t.l),relax_slack_pm=digits(slack(*ij,*b['face'],k))))
        packets.append(dict(seam=ij,forced=faces,roles=sorted(U),branches=[b for k,u,b in branches]))
    triple=set.intersection(*groups)
    assert not triple
    uncovered=[(u,v)for u,v in itertools.combinations(range(299),2)if all(u in t or v in t for t in groups)]
    deg=collections.Counter(z for p in uncovered for z in p)
    P=[i for i in range(299)if big(Q[i][2],'.25')]
    M=[i for i in range(299)if big(-Q[i][2],'.25')]
    assert not (set(P)&groups[1]) and not(set(M)&groups[0])
    def pop(u):return [len(u),len(u&set(P)),len(u&set(M))]
    return dict(packets=packets,
        convex=dict(rows=len(base),margin_pm=digits(min(margins))),
        pressure=dict(all_roles=len(set.union(*groups)),intersection=sorted(triple),pair_overlaps=[
          sorted(groups[i]&groups[j])for i,j in [(0,1),(0,2),(1,2)]],
          labels=[pop(s)for s in groups],donor=pop(set(range(299))),
          any_two=len(uncovered),two_removed_excluded=299*298//2-len(uncovered),partners_top=deg.most_common(12),
          same_grain_hits=sum((u in P and v in P)or(u in M and v in M)for u,v in uncovered),
          opposite_grain_hits=sum((u in P and v in M)or(u in M and v in P)for u,v in uncovered),
          deletion127_partners=sorted(v if u==127 else u for u,v in uncovered if 127 in (u,v))))
def physical_check():
    def center(x):
        return float((x.l+x.h)/(2*K))
    xy=[(center(x),center(y),center(t))for x,y,t in Q]
    def trial(omit=-1,moved=False):
        S=[]
        for k,(x,y,t)in enumerate(xy):
            if k==omit:continue
            if k==280 and moved:
                x-=.0076;y-=.108
            S.append((repr(x*1.0000002),repr(y*1.0000002),repr(t)))
        A=[tuple(map(rat,t))for t in S]
        assert all(sm(abs(x-Q[i][0]),'.12') and sm(abs(y-Q[i][1]),'.12') and sm(abs(t-Q[i][2]),'.0005')
          for (x,y,t),i in zip(A,[i for i in range(299)if i!=omit]))
        v=physical(S,'17.793642')
        x,y,a=A[262];u,w,b=A[280-(omit==278)]
        X,Y=u-x,w-y
        c,s=cs(a);h=pt('.5')+H(a)
        gaps=[abs(k)-h for k in (X*c+Y*s,Y*c-X*s,X,Y)]
        if moved:assert big(gaps[0],'.0118') and all(sm(g,'-.0075')for g in gaps[1:])
        else:assert big(gaps[2],0) and all(sm(gaps[i],0)for i in [0,1,3])
        v['face_gaps_pm']=[digits(g.l)for g in gaps]
        return v
    return dict(padded_donor=trial(),drop278=trial(278),switch=trial(278,True))
if __name__=='__main__':
    f=here/'cert.json';assert sha(f)=='05255c9928a19889fdfcdfe2ecd69bb9f3344bd974cc328b3cbe631db4d23689'
    info=replay(json.loads(payload(f)))
    print(info['pressure'])
    print('margin',info['convex'],[(t['seam'],[b['width_floor_pm']for b in t['branches']]) for t in info['packets']])
    info.update(dict(controls=physical_check(),pins=pins,certificate=sha(f),scale=K,round=R))
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    out.write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
    print(sha(out),'cpu',time.process_time(),'peak_KiB',resource.getrusage(0).ru_maxrss)

