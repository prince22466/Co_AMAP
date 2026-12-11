import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from control import test,sizes
Q=10**12
def need(o,m):
 if not o:raise ValueError(m)
def radial(n,t):
 z=[]
 for i in range(n//2):z.extend(sizes(t*F(n//2+i+1,2*(n//2))))
 if n%2:z.append(F(1))
 need(sum(a*a for a in z)==n,'proxy area');return z
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
@lru_cache(None)
def trig(sa):
 a=F(sa);need(abs(a)<5,'Taylor range');cs=[]
 for bias in (0,1):
  approx=sum((-1)**k*a**(2*k+bias)/math.factorial(2*k+bias)for k in range(32));cs.append(round(approx*Q))
 need(F(5)**64/math.factorial(64)<F(1,10**40),'Taylor bound');return cs
def shape(P):
 return [(round(F(str(x))*Q), round(F(str(y))*Q), *trig(str(a)))for x,y,a in P]
def margin(P,rs,T):
 # True signed axis separation (lower bound) with 1/Q quantized centers, sides,
 # unit axes. Max |d|<10, side<2; quotient flooring and all rounding covered by 64/Q.
 z=[(x,y,c,s,round(v*Q))for (x,y,c,s),v in zip(P,rs)];B=math.floor(T*Q);worst=10**30
 for i,(x,y,c,s,u) in enumerate(z):
  need(0<=x<=10*Q and 0<=y<=10*Q and 0<u<2*Q,'roundoff envelope')
  h=u*(abs(c)+abs(s))//(2*Q);worst=min(worst,x-h,y-h,B-x-h,B-y-h)
  for X,Y,C,S,v in z[:i]:
   d=x-X;e=y-Y;cs=abs(c*C+s*S)+abs(c*S-s*C)
   R=(u*Q*Q+v*cs)//(2*Q*Q);r=(v*Q*Q+u*cs)//(2*Q*Q)
   gp=max(max(abs(d*c+e*s),abs(e*c-d*s))//Q-R,max(abs(d*C+e*S),abs(e*C-d*S))//Q-r);worst=min(worst,gp)
 return F(worst-64,Q)
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (6,11,18):bases.setdefault(n,[]).append(r)
 out={};fixture=test()[1];fixture['unit_routes']=route(Path('corridor6.csv'))
 for n,G in [(11,D('3.98')),(18,D('4.98'))]:
  dd=Path(f'n{n}');tr=json.loads((dd/'traces.json').read_text());need(len(tr)==36,'12 seeds x three');arms={}
  for a in ['unit','fixed','swap']:
   ss=sorted((r for r in tr if r['arm']==a),key=lambda r:r['seed']);log=[];phys=[];num=0;worst=F(100);maxA=F(0);dist=[];fb=0
   for r in ss:
    seed=r['seed'];f=dd/f'{a}_{seed}.csv';z=route(f);log.append(z);perm=None;prior=None;fb+=r['lp_fallbacks']
    for k,s in enumerate(r['stage']):
     t=F(s['t']);need(t==([F('.11'),F('.085'),F('.06'),F('.04'),F('.02'),F(0)][k] if a!='unit'else 0),'temperatures');ix=list(s['perm']);rr=radial(n,t)
     need(sorted(ix)==list(range(n))and (perm is None or ix==perm),'size permutation continuity');perm=ix
     if not s['events']:continue
     need(a=='swap'and t>0,'non-swap event');P=shape(s['before']);T=F(math.ceil(G))+F('.37');v=margin(P,[rr[i]for i in ix],T);need(v>0,'before move overlaps');worst=min(worst,v)
     for i,j,d,_ in s['events']:
      u=abs(rr[ix[i]]-rr[ix[j]]);need(u>0,'trivial swap');maxA=max(maxA,u);ddx=F(P[i][0]-P[j][0],Q);ddy=F(P[i][1]-P[j][1],Q);need(ddx**2+ddy**2>(T/3+F(2,Q))**2,'not distant');dist.append(d);ix[i],ix[j]=ix[j],ix[i];v=margin(P,[rr[l]for l in ix],T);need(v>0,'illegal swap');worst=min(worst,v);num+=1
    phys.append(f.name)
   best=min(range(len(ss)),key=lambda i:D(log[i]['raw']));arms[a]=dict(all_three_accepted=len(ss),seeds_below=sum(all(D(j)<G for j in v.values())for v in log),best=log[best],best_file=phys[best],per_seed=[v['raw']for v in log],proxy_intercage_swaps=num,min_verified_proxy_gap=None if num==0 else float(worst),max_side_change=float(maxA),min_intercage_distance=None if not dist else min(dist),LP_fallbacks=fb)
  _,_,base,msg=metric(n,bases[n]);need(msg=='ok','S13');out[n]=dict(n=n,target=str(G),S13=base,arms=arms,swap_beats_fixed=sum(D(s)<D(f)for s,f in zip(arms['swap']['per_seed'],arms['fixed']['per_seed'])))
 return dict(control=fixture,calibrations=out)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
