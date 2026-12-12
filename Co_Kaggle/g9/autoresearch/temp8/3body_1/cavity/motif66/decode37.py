"""Coordinate-blind physical reconstruction from symbol37.json; no source pose loader."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import math,json,sys,csv,io,itertools,time,heapq,warnings,hashlib
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from pathlib import Path
warnings.filterwarnings('ignore',category=OptimizeWarning)
iv=mp.iv;iv.dps=45;I=iv.mpf
ROOT=Path(__file__).resolve().parent
PAD=2e-7;BP=1+3e-7
def need(k,m):
    if not k:raise ValueError(m)
def certify(rows,W=None):
    text=io.StringIO();ww=csv.DictWriter(text,fieldnames=('id','n','square_id','x','y','angle'));ww.writeheader();ww.writerows(rows);text=text.getvalue();out={}
    for k,opt in [('raw',None),('round_trip','round_trip'),('default',None)]:
        rr=rows if k=='raw'else list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(text),float_precision=opt).to_csv(index=False))))
        _,_,side,msg=metric(len(rr),rr);need(msg=='ok','metric '+msg)
        p=[(I(str(r['x'])),I(str(r['y'])),iv.cos(I(str(r['angle']))),iv.sin(I(str(r['angle']))))for r in rr];g=[];m=None
        for x,y,c,s in p:
            h=(abs(c)+abs(s))/2
            if W is not None:
                z=min(x-h,y-h,I(str(W))-x-h,I(str(W))-y-h);m=z if m is None else min(z,m)
        for (x,y,c,s),(X,Y,C,S)in itertools.combinations(p,2):
            v=[]
            for a,b in ((c,s),(-s,c),(C,S),(-S,C)):
                sep=abs((x-X)*a+(y-Y)*b)-(abs(c*a+s*b)+abs(-s*a+c*b)+abs(C*a+S*b)+abs(-S*a+C*b))/2;v.append(sep.a)
            g.append(max(v))
        low=min(g);need(low>0,'nonpositive interval gap');need(m is None or m>=0,'box not certified')
        out[k]=dict(side=side,smallest_pair_gap_lower=float(low),smallest_wall_gap_lower=None if m is None else float(m.a))
    return out,text
def setup(data,deg,rigid):
    n=data['n'];ang=np.zeros(n);banks=data['bank_rank_sites'];tr=data['train_rank_ids'];alpha=math.radians(deg);c=math.cos(alpha);s=math.sin(alpha)
    u={'negative':np.array([c,-s]),'positive':np.array([s,-c]),'mid':np.array([.5**.5,-.5**.5])}
    for g,rs in tr.items():
        for row in rs:
            for i in row:ang[i]={'negative':-alpha,'positive':alpha,'mid':math.pi/4}[g]
    ids=sorted(i for rs in tr.values() for row in rs for i in row);pdim=2*len(ids)+1;D=np.zeros((n,2,pdim));off=np.zeros((n,2))
    for k,i in enumerate(ids):D[i,0,2*k]=D[i,1,2*k+1]=1
    for name,l in banks.items():
        for i,k,m in l:
            for j,(r,high)in enumerate(((k,name[0]=='R'),(m,name[1]=='T'))):
                a=.5+PAD+r*BP
                if high:off[i,j]=-a;D[i,j,-1]=1
                else:off[i,j]=a
    ex=np.column_stack((np.cos(ang),np.sin(ang)));ey=np.column_stack((-ex[:,1],ex[:,0]));axes=np.stack(np.broadcast_arrays(ex[:,None,:],ey[:,None,:],ex[None,:,:],ey[None,:,:]),axis=2)
    h=sum(np.abs(np.sum(axes*z,axis=3))for z in (ex[:,None,None,:],ey[:,None,None,:],ex[None,:,None,:],ey[None,:,None,:]))/2
    A=[];b=[];AE=[];BE=[];ez=np.zeros(pdim);ez[-1]=1
    def ge(i,j,ax,r,equal=False):
        a=ax@(D[i]-D[j]);v=-r+ax@(off[j]-off[i])
        if equal:AE.append(a);BE.append(v)
        else:A.append(a);b.append(v)
        return a,v
    for i in ids:
        hp=(abs(ex[i,0])+abs(ex[i,1]))/2+PAD
        for j in (0,1):
            A.extend([-D[i,j],D[i,j]-ez]);b.extend([off[i,j]-hp,-hp-off[i,j]])
    for i,j,k,sign in data['signed_incidence']:ge(i,j,sign*axes[i,j,k],h[i,j,k]+PAD)
    for name,rows in tr.items():
        v=u[name]
        for row in rows:
            for a,z in zip(row,row[1:]):
                if rigid:
                    ge(a,z,v,BP,True);ge(a,z,np.array([-v[1],v[0]]),0,True)
                else:ge(a,z,v,1+PAD)
    # All row ranks are intrinsic; old contacts to opposite arms and corners carry global order.
    return n,pdim,ang,D,off,axes,h,np.array(A),np.array(b),np.array(AE).reshape((-1,pdim)),np.array(BE)
def trial(data,deg,rigid):
    n,m,ang,D,off,axes,h,A,b,AE,BE=setup(data,deg,rigid);c=np.zeros(m);c[-1]=1;cnt=0;last=0;gen=0;queue=[];bestrel=None;branches=0
    bounds=[(-1,15)]*(m-1)+[(math.sqrt(n),12)]
    def test(ad,bd):
        nonlocal cnt,last,gen,bestrel
        cnt+=1;res=linprog(c,A_ub=np.vstack([A,*ad])if ad else A,b_ub=np.r_[b,bd]if ad else b,A_eq=AE if len(AE)else None,b_eq=BE if len(AE)else None,bounds=bounds,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':1.})
        if not res.success:return None
        x=res.x;P=np.einsum('ijk,k->ij',D,x)+off;dx=P[None,:,:]-P[:,None,:];pr=np.einsum('ijkm,ijm->ijk',axes,dx)
        gap=(abs(pr)-h).max(axis=2);np.fill_diagonal(gap,np.inf);ij=tuple(map(int,np.unravel_index(np.argmin(gap),gap.shape)));w=float(x[-1])
        if bestrel is None:bestrel=w
        if gap[ij]>-5e-9:return (P,w)
        gen+=1;heapq.heappush(queue,(w,gen,ij,pr[ij],ad,bd));return None
    r=test([],[])
    while r is None and queue and cnt<64:
        _,_,(i,j),proj,aa,bb=heapq.heappop(queue);branches+=1;score=[]
        for k in range(4):
            for sig in (-1,1):
                v=axes[i,j,k]*sig;a=v@(D[i]-D[j]);d=-h[i,j,k]-PAD+v@(off[j]-off[i]);key=tuple(np.round(a,10))+(round(d,10),)
                if not any(z[1]==key for z in score):score.append((float(sig*proj[k]-h[i,j,k]),key,a,d))
        for _,_,a,d in sorted(score,key=lambda z:-z[0]):
            if cnt==64:break
            r=test(aa+[a],bb+[d])
            if r is not None:break
    raw=None;w=None;pp=None
    if r is not None:
        P,w=r;xy=P*(1+4e-8);p=(abs(np.cos(ang))+abs(np.sin(ang)))/2
        raw=float(np.max((P+p[:,None]).max(axis=0)-(P-p[:,None]).min(axis=0)))
        wd=float(np.max((xy+p[:,None]).max(axis=0)-(xy-p[:,None]).min(axis=0)))
        pp=[dict(id=i,n=n,square_id=i,x=format(v[0],'.17g'),y=format(v[1],'.17g'),angle=format(ang[i],'.17g'))for i,v in enumerate(xy)]
    else:wd=None
    return dict(angle_degrees=deg,lps=cnt,overlap_branches_expanded=branches,unbranched_lp_lower=bestrel,legal_raw_bbox=raw,hardened_bbox=wd),pp
def arm(data,mode):
    rigid=mode=='rigid';cache={};bposes=None;bw=math.inf;start=time.process_time()
    def f(a):
        nonlocal bposes,bw
        a=round(float(a),9)
        if a in cache:return
        if time.process_time()-start>285:return
        z,p=trial(data,a,rigid);cache[a]=z
        if p is not None and z['hardened_bbox']<bw:bw=z['hardened_bbox'];bposes=p
    # Stage-1 frozen shared scalar-search budget: 7 broad evaluations, 3 levels of six local offsets.
    # No measured source angle. Select by full legal cost, or LP lower if none.
    for a in (30,32.5,35,37.5,40,42.5,45):f(a)
    for step in (0.625,0.15625,0.0390625):
        ctr=min(cache,key=lambda a:(cache[a]['hardened_bbox'] is None,cache[a]['hardened_bbox'] or cache[a]['unbranched_lp_lower'] or 1e9))
        for j in (-3,-2,-1,1,2,3):
            a=ctr+step*j
            if not 30<=a<=45 or round(a,9) in cache:
                alts=[round(ctr+step*k/16,9)for k in range(1,80)]+[round(ctr-step*k/16,9)for k in range(1,80)]
                a=next(z for z in alts if 30<=z<=45 and z not in cache)
            f(a)
    ok=None
    if bposes:
        ok,txt=certify(bposes);(ROOT/(mode+'37.csv')).write_text(txt)
    return dict(mode=mode,search_limits='25 scalar angle trials, <=64 LPs/trial, one thread, <=300 CPU seconds',trials=list(cache.values()),best_verified_routes=ok,gate_pass=bool(ok and all(float(v['side'])<=6.605 for v in ok.values())))
if __name__=='__main__':
    data=json.loads((ROOT/'symbol37.json').read_text());need(set(data)=={'bank_rank_sites','n','signed_incidence','train_rank_ids'},'source leak')
    mode=sys.argv[1];need(mode in('free','rigid'),'arm');print(json.dumps(arm(data,mode),indent=2))

