"""Exact interval fixture and mounted n52, no n53 target pose IO."""
import hashlib,io,sys,csv,json,itertools
from fractions import Fraction as F
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
iv=mp.iv;iv.dps=60;I=iv.mpf;W=F(389,50);IDS=[4,5,10,21,41,42,44,45,46]
def need(v,m):
    if not v:raise ValueError(m)
def ivf(x):return I(x.numerator)/x.denominator
def source(p):
    p=Path(p);need(hashlib.sha256(p.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    with p.open()as f:
        h=f.readline();rr=[]
        for l in f:
            if l.split(',',2)[1]=='52':rr+=list(csv.DictReader([h,l]))
            if len(rr)==52:break
    need([int(r['square_id'])for r in rr]==list(range(52)),'IDs');return rr
def routes(rr,wall=False):
    st=io.StringIO();ww=csv.DictWriter(st,fieldnames=('id','n','square_id','x','y','angle'));ww.writeheader();ww.writerows(rr);text=st.getvalue();out={}
    for k,opt in [('raw',None),('round_trip','round_trip'),('default',None)]:
        row=rr if k=='raw'else list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(text),float_precision=opt).to_csv(index=False))))
        _,_,side,msg=metric(len(row),row);need(msg=='ok','metric '+msg)
        p=[(I(str(r['x'])),I(str(r['y'])),iv.cos(I(str(r['angle']))),iv.sin(I(str(r['angle']))))for r in row]
        vv=[];walls=[]
        for x,y,c,s in p:
            h=(abs(c)+abs(s))/2
            if wall:walls.append(min(ivf(W/2)-abs(x)-h,ivf(W/2)-abs(y)-h).a)
        for (x,y,c,s),(X,Y,C,S)in itertools.combinations(p,2):
            gaps=[]
            for a,b in ((c,s),(-s,c),(C,S),(-S,C)):
                gaps.append((abs((x-X)*a+(y-Y)*b)-(abs(c*a+s*b)+abs(-s*a+c*b)+abs(C*a+S*b)+abs(-S*a+C*b))/2).a)
            vv.append(max(gaps))
        # Algebraic axis-aligned exact touching can straddle 0 at ~10^-60 with interval arithmetic.
        # Resolve all nonpositive intervals using exact rational x/y separation if both tiles upright.
        if min(vv)<0:
            kk=0
            for i,j in itertools.combinations(range(len(row)),2):
                if vv[kk]<0:
                    u,v=row[i],row[j];ok=F(u['angle'])==F(v['angle'])==0 and max(abs(F(u['x'])-F(v['x'])),abs(F(u['y'])-F(v['y'])))>=1
                    need(ok,'unresolved literal pair '+str((i,j,float(vv[kk]))));vv[kk]=I(0)
                kk+=1
        need(not walls or min(walls)>0,'wall')
        out[k]=dict(side=side,smallest_pair_separation_lower=float(min(vv)),wall_clearance_lower=(float(min(walls))if walls else None))
    return out,text
def fixture():
    # Analytic common interval 0.32 <= tan(theta/2) <= 0.34. Use monotonic sin,cos on this interval.
    a,b=F(8,25),F(17,50);co=lambda t:(1-t*t)/(1+t*t);si=lambda t:2*t/(1+t*t)
    cl,ch=co(b),co(a);sl,sh=si(a),si(b);D=F(27,10)
    need(sl>=F(55,100)and sh<F(75,100)and cl>F(75,100) and D-ch>F(3,2)and D-cl<F(5,2),'finite contact segments')
    gap=cl*(D-ch-sh)-1;need(gap>0,'two-key interval')
    need(F(27,10)-F(7,5)==F(13,10),'pair')
    # Matched negative: same keys, narrow prescribed separation D=2.6. Contact faces alone still clear.
    t=F(1,3);c=co(t);s=si(t);dx=F(13,5)-c-s;need(c*dx<1 and s*dx<1,'coupled negative')
    need(F(1,2)<F(75,100)**2,'fixed 45-degree left contact y=sqrt(.5), misses finite guard')
    pad=F(2,10**7);h=(c+s)/2;poses=[(F(1,4),F(-1,2),'0'),(F(-1,2),F(5,4),'0'),(F(2),F(-1,2),'0'),(D+F(1,2),F(21,20),'0'),(h+pad,h+pad,str(float(mp.atan(mp.mpf(3)/4)))),(D-h-pad,h+pad,str(float(mp.atan(mp.mpf(3)/4))))]
    rr=[dict(id=i,n=6,square_id=i,x=str(float(x)),y=str(float(y)),angle=t)for i,(x,y,t)in enumerate(poses)];o,tx=routes(rr)
    return dict(common_t_interval=[str(a),str(b)],all_interval_pair_separation_lower=str(gap),endpoints_finite=True,matched_fixed_45_left_contact_valid=False,matched_narrow_pair_collision=True,csv_sha=hashlib.sha256(tx.encode()).hexdigest(),routes=o),tx
if __name__=='__main__':
    q,tx=fixture();r,_=routes(source(sys.argv[1]),True);print(json.dumps(dict(fixture=q,source_admitted_unchanged=r),indent=2))
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(tx)

