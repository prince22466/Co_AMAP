import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(o,m):
 if not o:raise ValueError(m)
@lru_cache(None)
def signed_trig(a):
 a=F(a);need(abs(a)<2,'Taylor range');cs=[];Q=10**14
 for bias in (0,1):
  approx=sum((-1)**k*a**(2*k+bias)/math.factorial(2*k+bias)for k in range(18));cs.append(F(round(approx*Q),Q))
 return cs
def strict_poly(rr):
 z=[(F(r['x']),F(r['y']),*signed_trig(r['angle']))for r in rr];eps=F(40,10**14);m=F(999);need(all(abs(x)<12 and abs(y)<12 for x,y,_,_ in z),'error envelope')
 for i,(x,y,c,s) in enumerate(z):
  for X,Y,C,S in z[:i]:
   dx=x-X;dy=y-Y;need(abs(dx)<12 and abs(dy)<12,'center-difference envelope');sep=max(abs(dx*c+dy*s),abs(dy*c-dx*s),abs(dx*C+dy*S),abs(dy*C-dx*S));r=(1+abs(c*C+s*S)+abs(c*S-s*C))/2;m=min(m,sep-r-eps)
 need(m>0,'unresolved strict polygon clearance');return float(m)
@lru_cache(None)
def trigb(a):
 a=F(a);need(abs(a)<2,'Taylor range');e=F(2)**36/math.factorial(36);need(e<F(1,10**29),'Taylor error');c=abs(sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(18)));s=abs(sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(18)));b=(c+s)/2-c*s;return b+4*e
def loadverify(f):
 rr=list(csv.DictReader(open(f)));z={};n=len(rr)
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(n,[dict(t,square_id=str(i))for i,t in enumerate(rs)]);need(msg=='ok',f'{f}: {msg}');z[label]=s
 return z,rr
def depth(iv):
 # No burden at a common endpoint. Close before opening.
 ev=sorted([(l,1)for l,r in iv]+[(r,-1)for l,r in iv]);cr=0;mx=0
 for _,d in ev:cr+=d;mx=max(mx,cr)
 return mx
def frozen_tiers(rs):
 out={}
 for q in (1,2,4):
  iv=[[],[]]
  for r in rs:
   c,s=map(abs,signed_trig(r['angle']));b=(c+s)/2-c*s/q-F(4,10**14)
   for ax,k in enumerate(('x','y')):
    v=F(r[k]);iv[ax].append((v-b,v+b))
  out[q]=[depth(z)for z in iv]
 return out
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13')
 need(depth([(0,1),(1,2)])==1,'touch ties');need(depth([(0,1)]*6)==6,'6-fold');need(depth([(F(0),F(1)),(F(1)-F(1,10**10),F(2))])==2,'narrow overlap')
 out={}
 for ns in sorted(Path('.').glob('r[0-9]*.json')):
  n=int(ns.stem[1:]);L={11:3.98,18:4.98,57:7.993}.get(n);K=math.ceil(L)-1;sc=list(csv.DictReader(open(src)));rows=[t for t in sc if int(t['n'])==n]
  if rows:_,_,s0,msg=metric(n,rows);need(msg=='ok','S13 rejection')
  else:s0=str(math.ceil(math.sqrt(n)))
  data=json.loads(ns.read_text());rob=Path(f'raw{n}.json');ro=json.loads(rob.read_text()) if rob.exists()else[]
  stats={}
  for arm in ['tracks','free','raw']:
   f=Path(f'n{n}_{arm}.csv')
   if not f.exists():continue
   z,rs=loadverify(f);bs=[trigb(r['angle'])for r in rs];cols=[[F(r[a])for r in rs]for a in ('x','y')]
   if arm=='tracks':
    ts=json.load(open(f'n{n}_tracks_schedule.json'))
    need(len(ts)==2,'axis count');slacks=[]
    for ax,lanes in enumerate(ts):
     need(len(lanes)==K and all(isinstance(s,int) and not isinstance(s,bool) for ids in lanes for s in ids) and sorted(t for ids in lanes for t in ids)==list(range(n)),'coverage')
     slacks.extend(cols[ax][j]-cols[ax][i]-bs[i]-bs[j]for ids in lanes for i,j in zip(ids,ids[1:]))
    need(min(slacks)>0,'track collision')
   sides=[[s['side']for s in d.get('results',[])if s['arm']==arm and s['side'] is not None]for d in data] if arm!='raw'else [d['sides']for d in ro]
   saved=sorted(Path('seeds').glob(f'n{n}_{arm}_*.csv'));V=[loadverify(p)[0]for p in saved];need(len(V)==len(sides),'per-seed saved rows');gates=sum(all(D(v[j])<D(str(L))for j in v)for v in V)
   stats[arm]={'all_route_per_seed_gates':gates,'strict_min_SAT_projection_gap_best':strict_poly(rs),'best_on_three_routes':z,'S13_raw_minus_best':str(D(s0)-D(z['raw'])),'valid_sub_target_seeds':sum(min(zz,default=999)<L for zz in sides),'total_seeds':len(sides),'verified_interval_depth_upper':[depth([(v-b,v+b)for v,b in zip(col,bs)])for col in cols], 'per_seed': [min(zz,default=None)for zz in sides]}
   if n==57:stats[arm]['post_hoc_frozen_tier_depth_lower']=frozen_tiers(rs)
   if arm=='tracks':stats[arm]['min_reserved_gap_lower']=float(min(slacks))
  out[n]=dict(baseline=s0,L=L,arms=stats)
 return out
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
